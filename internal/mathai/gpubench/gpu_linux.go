//go:build linux && cgo

package gpubench

/*
#cgo LDFLAGS: -ldl

#include <dlfcn.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

typedef struct {
    int32_t BaseScore;
    int32_t Rounds;
    int32_t YouCaiBiKao;
    int32_t Pad0;
} hm_rule_cfg;

typedef void* (*fn_sycl_create)(int, const uint64_t*, size_t, const uint64_t*, size_t, char*, size_t);
typedef void  (*fn_sycl_str)(void*, char*, size_t);
typedef int   (*fn_sycl_eval)(void*, const void*, int32_t, void*, char*, size_t);
typedef int   (*fn_sycl_run)(void*, uint64_t, uint64_t, int32_t, int32_t, int32_t, hm_rule_cfg, int32_t, void*, char*, size_t);
typedef void  (*fn_sycl_destroy)(void*);

static void* hm_gb_dlopen(const char* path) {
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}
static const char* hm_gb_dlerror(void) {
    const char* e = dlerror();
    return e ? e : "unknown dlerror";
}
static void* hm_gb_dlsym(void* h, const char* name) {
    return dlsym(h, name);
}
static void* hm_call_create(void* fn, int dev, const uint64_t* suit, size_t slen, const uint64_t* honor, size_t hlen, char* err, size_t ecap) {
    return ((fn_sycl_create)fn)(dev, suit, slen, honor, hlen, err, ecap);
}
static void hm_call_str(void* fn, void* h, char* buf, size_t cap) {
    ((fn_sycl_str)fn)(h, buf, cap);
}
static int hm_call_eval(void* fn, void* h, const void* views, int32_t cnt, void* acts, char* err, size_t ecap) {
    return ((fn_sycl_eval)fn)(h, views, cnt, acts, err, ecap);
}
static int hm_call_run(void* fn, void* h, uint64_t base_seed, uint64_t stride, int32_t nseeds, int32_t mode, int32_t polB, hm_rule_cfg cfg, int32_t batch, void* out, char* err, size_t ecap) {
    return ((fn_sycl_run)fn)(h, base_seed, stride, nseeds, mode, polB, cfg, batch, out, err, ecap);
}
static void hm_call_destroy(void* fn, void* h) {
    ((fn_sycl_destroy)fn)(h);
}
*/
import "C"

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"unsafe"

	_ "embed"
)

//go:embed kernel.cu
var kernelSource string

//go:embed sycl_bridge.sycl
var syclBridgeSource string

type syclLibAPI struct {
	libPath    string
	handle     unsafe.Pointer
	fnCreate   unsafe.Pointer
	fnSummary  unsafe.Pointer
	fnStats    unsafe.Pointer
	fnEval     unsafe.Pointer
	fnRun      unsafe.Pointer
	fnDestroy  unsafe.Pointer
}

var (
	syclLibOnce sync.Once
	sharedSycl  *syclLibAPI
	sharedSyclE error
)

func findICPX() string {
	if p := strings.TrimSpace(os.Getenv("HACHIMITSU_ICPX")); p != "" {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	if p, err := exec.LookPath("icpx"); err == nil {
		return p
	}
	candidates := []string{}
	if cp := strings.TrimSpace(os.Getenv("CONDA_PREFIX")); cp != "" {
		candidates = append(candidates, filepath.Join(cp, "bin", "icpx"))
	}
	if exe, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exe)
		candidates = append(candidates,
			filepath.Join(filepath.Dir(exeDir), ".conda", "bin", "icpx"),
			filepath.Join(exeDir, ".conda", "bin", "icpx"),
		)
	}
	candidates = append(candidates, filepath.Join(".conda", "bin", "icpx"))
	if home, err := os.UserHomeDir(); err == nil {
		if matches, err := filepath.Glob(filepath.Join(home, "miniconda3", "envs", "*", "bin", "icpx")); err == nil {
			candidates = append(candidates, matches...)
		}
	}
	for _, c := range candidates {
		if st, err := os.Stat(c); err == nil && !st.IsDir() {
			return c
		}
	}
	return ""
}

func resolveOrBuildSyclLib() (string, error) {
	if p := strings.TrimSpace(os.Getenv("HACHIMITSU_SYCL_LIB")); p != "" {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p, nil
		}
	}

	h := sha256.Sum256([]byte(kernelSource + "\n---\n" + syclBridgeSource + "|v8-sycl-2-precise-zopt0"))
	hashHex := hex.EncodeToString(h[:8])
	cacheDir := gpuCacheDir()
	cachedSO := filepath.Join(cacheDir, fmt.Sprintf("libhachimitsu_sycl_%s.so", hashHex))
	if st, err := os.Stat(cachedSO); err == nil && !st.IsDir() && st.Size() > 4096 {
		return cachedSO, nil
	}

	// Check prebuilt libhachimitsu_sycl.so alongside executable or in bin/.
	if exe, err := os.Executable(); err == nil {
		cand := filepath.Join(filepath.Dir(exe), "libhachimitsu_sycl.so")
		if st, err := os.Stat(cand); err == nil && !st.IsDir() {
			return cand, nil
		}
	}
	if st, err := os.Stat(filepath.Join("bin", "libhachimitsu_sycl.so")); err == nil && !st.IsDir() {
		return filepath.Join("bin", "libhachimitsu_sycl.so"), nil
	}

	icpx := findICPX()
	if icpx == "" {
		return "", fmt.Errorf("gpubench: Intel SYCL compiler (icpx) not found and no prebuilt libhachimitsu_sycl.so present; activate .conda or set HACHIMITSU_ICPX / HACHIMITSU_SYCL_LIB")
	}

	srcDir := filepath.Join(cacheDir, "sycl-src-"+hashHex)
	if err := os.MkdirAll(srcDir, 0o755); err != nil {
		return "", fmt.Errorf("gpubench: mkdir %s: %w", srcDir, err)
	}
	defer os.RemoveAll(srcDir)

	if err := os.WriteFile(filepath.Join(srcDir, "kernel.cu"), []byte(kernelSource), 0o644); err != nil {
		return "", err
	}
	bridgePath := filepath.Join(srcDir, "sycl_bridge.cpp")
	if err := os.WriteFile(bridgePath, []byte(syclBridgeSource), 0o644); err != nil {
		return "", err
	}

	tmpSO := cachedSO + ".tmp"
	icpxDir := filepath.Dir(icpx)
	condaRoot := filepath.Dir(icpxDir)
	rpathArg := fmt.Sprintf("-Wl,-rpath,%s/lib:%s/compiler/lib", condaRoot, condaRoot)
	cmd := exec.Command(icpx,
		"-O3", "-ffp-model=precise", "-fno-fast-math", "-fsycl", "-std=c++20",
		"-Xs", "-ze-opt-disable -ze-opt-large-register-file",
		"-shared", "-fPIC", rpathArg, bridgePath, "-o", tmpSO,
	)
	cmd.Dir = srcDir
	out, err := cmd.CombinedOutput()
	if err != nil {
		_ = os.Remove(tmpSO)
		return "", fmt.Errorf("gpubench: icpx SYCL build failed: %w\n%s", err, string(out))
	}
	if err := os.Rename(tmpSO, cachedSO); err != nil {
		_ = os.Remove(tmpSO)
		return "", err
	}
	return cachedSO, nil
}

func loadSyclLib() (*syclLibAPI, error) {
	syclLibOnce.Do(func() {
		libPath, err := resolveOrBuildSyclLib()
		if err != nil {
			sharedSyclE = err
			return
		}
		cp := C.CString(libPath)
		defer C.free(unsafe.Pointer(cp))
		h := C.hm_gb_dlopen(cp)
		if h == nil {
			sharedSyclE = fmt.Errorf("gpubench: dlopen(%s): %s", libPath, C.GoString(C.hm_gb_dlerror()))
			return
		}
		lookup := func(name string) (unsafe.Pointer, error) {
			cn := C.CString(name)
			defer C.free(unsafe.Pointer(cn))
			sym := C.hm_gb_dlsym(h, cn)
			if sym == nil {
				return nil, fmt.Errorf("gpubench: missing symbol %s in %s", name, libPath)
			}
			return sym, nil
		}
		api := &syclLibAPI{libPath: libPath, handle: h}
		if api.fnCreate, err = lookup("hm_sycl_create"); err != nil {
			sharedSyclE = err
			return
		}
		if api.fnSummary, err = lookup("hm_sycl_device_summary"); err != nil {
			sharedSyclE = err
			return
		}
		if api.fnStats, err = lookup("hm_sycl_kernel_stats"); err != nil {
			sharedSyclE = err
			return
		}
		if api.fnEval, err = lookup("hm_sycl_eval_views"); err != nil {
			sharedSyclE = err
			return
		}
		if api.fnRun, err = lookup("hm_sycl_run_matches"); err != nil {
			sharedSyclE = err
			return
		}
		if api.fnDestroy, err = lookup("hm_sycl_destroy"); err != nil {
			sharedSyclE = err
			return
		}
		sharedSycl = api
	})
	return sharedSycl, sharedSyclE
}

// Engine holds a live Intel GPU SYCL/Level-Zero context, device-resident DP tables,
// and compiled pure-V8 sub-group-cooperative kernels.
type Engine struct {
	api        *syclLibAPI
	handle     unsafe.Pointer
	deviceName string
	kernelInfo string
	closed     bool
}

// NewEngine initializes the Intel GPU via SYCL/Level-Zero, uploads the 15.75 MB
// exact suit+honor DP tables, and prepares the pure-V8 kernels.
func NewEngine(deviceOrdinal int) (*Engine, error) {
	api, err := loadSyclLib()
	if err != nil {
		return nil, err
	}
	suit, honor := loadOrBuildTables()
	errBuf := make([]byte, 512)
	h := C.hm_call_create(
		api.fnCreate,
		C.int(deviceOrdinal),
		(*C.uint64_t)(unsafe.Pointer(&suit[0])),
		C.size_t(len(suit)),
		(*C.uint64_t)(unsafe.Pointer(&honor[0])),
		C.size_t(len(honor)),
		(*C.char)(unsafe.Pointer(&errBuf[0])),
		C.size_t(len(errBuf)),
	)
	if h == nil {
		return nil, fmt.Errorf("gpubench: %s", strings.TrimRight(string(errBuf), "\x00"))
	}
	sumBuf := make([]byte, 256)
	statBuf := make([]byte, 256)
	C.hm_call_str(api.fnSummary, h, (*C.char)(unsafe.Pointer(&sumBuf[0])), C.size_t(len(sumBuf)))
	C.hm_call_str(api.fnStats, h, (*C.char)(unsafe.Pointer(&statBuf[0])), C.size_t(len(statBuf)))
	return &Engine{
		api:        api,
		handle:     h,
		deviceName: strings.TrimRight(string(sumBuf), "\x00"),
		kernelInfo: strings.TrimRight(string(statBuf), "\x00"),
	}, nil
}

func (e *Engine) DeviceSummary() string {
	if e == nil {
		return "unavailable"
	}
	return e.deviceName
}

func (e *Engine) KernelStats() string {
	if e == nil || e.closed {
		return "unavailable"
	}
	return e.kernelInfo
}

func (e *Engine) Close() {
	if e == nil || e.closed {
		return
	}
	e.closed = true
	if e.handle != nil {
		C.hm_call_destroy(e.api.fnDestroy, e.handle)
		e.handle = nil
	}
}

func (e *Engine) EvalViews(views []GpuView) ([]GpuAction, error) {
	if len(views) == 0 {
		return nil, nil
	}
	if e == nil || e.closed || e.handle == nil {
		return nil, fmt.Errorf("gpubench: engine closed")
	}
	acts := make([]GpuAction, len(views))
	errBuf := make([]byte, 512)
	rc := C.hm_call_eval(
		e.api.fnEval,
		e.handle,
		unsafe.Pointer(&views[0]),
		C.int32_t(len(views)),
		unsafe.Pointer(&acts[0]),
		(*C.char)(unsafe.Pointer(&errBuf[0])),
		C.size_t(len(errBuf)),
	)
	if rc != 0 {
		return nil, fmt.Errorf("gpubench: %s", strings.TrimRight(string(errBuf), "\x00"))
	}
	return acts, nil
}

func (e *Engine) RunMatchesBatch(baseSeed, seedStride uint64, numSeeds int, mode int32, policyB PolicyKind, cfg GpuRuleConfig, batchSeeds int) ([]GpuMatchOut, error) {
	if numSeeds <= 0 {
		return nil, nil
	}
	if e == nil || e.closed || e.handle == nil {
		return nil, fmt.Errorf("gpubench: engine closed")
	}
	lanesPerSeed := 1
	if mode == 1 {
		lanesPerSeed = 2
	}
	allOut := make([]GpuMatchOut, numSeeds*lanesPerSeed)
	errBuf := make([]byte, 512)
	cCfg := C.hm_rule_cfg{
		BaseScore:   C.int32_t(cfg.BaseScore),
		Rounds:      C.int32_t(cfg.Rounds),
		YouCaiBiKao: C.int32_t(cfg.YouCaiBiKao),
		Pad0:        C.int32_t(cfg.Pad0),
	}
	rc := C.hm_call_run(
		e.api.fnRun,
		e.handle,
		C.uint64_t(baseSeed),
		C.uint64_t(seedStride),
		C.int32_t(numSeeds),
		C.int32_t(mode),
		C.int32_t(policyB),
		cCfg,
		C.int32_t(batchSeeds),
		unsafe.Pointer(&allOut[0]),
		(*C.char)(unsafe.Pointer(&errBuf[0])),
		C.size_t(len(errBuf)),
	)
	if rc != 0 {
		return nil, fmt.Errorf("gpubench: %s", strings.TrimRight(string(errBuf), "\x00"))
	}
	return allOut, nil
}
