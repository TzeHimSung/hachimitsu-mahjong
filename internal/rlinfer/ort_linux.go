//go:build linux && cgo

// Package rlinfer provides a thread-safe in-process ONNX Runtime inference engine
// for Hangzhou Mahjong RL policies on Linux (amd64). It dynamically loads
// libonnxruntime.so via dlopen (no link-time ORT dependency, zero third-party Go
// modules) and supports CPU, Intel OpenVINO (GPU/CPU), and NVIDIA CUDA execution
// providers through the official append-only OrtApi C vtable.
package rlinfer

/*
#cgo LDFLAGS: -ldl

#include <dlfcn.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const void* (*GetApi)(uint32_t version);
    const char* (*GetVersionString)(void);
} hm_ort_api_base;

typedef const char* (*fn_get_err_msg)(const void* status);
typedef void        (*fn_release_obj)(void* obj);
typedef void*       (*fn_create_env)(int log_level, const char* logid, void** out_env);
typedef void*       (*fn_create_cpu_mem)(int alloc_type, int mem_type, void** out_mem);
typedef void*       (*fn_create_sess_opts)(void** out_opts);
typedef void*       (*fn_set_int_opt)(void* opts, int val);
typedef void*       (*fn_create_session)(const void* env, const char* model_path, const void* opts, void** out_sess);
typedef void*       (*fn_get_meta)(const void* sess, void** out_meta);
typedef void*       (*fn_get_default_alloc)(void** out_alloc);
typedef void*       (*fn_lookup_meta)(const void* meta, void* alloc, const char* key, char** out_val);
typedef void*       (*fn_alloc_free)(void* alloc, void* ptr);
typedef void*       (*fn_create_tensor)(const void* mem_info, void* data, size_t data_len, const int64_t* shape, size_t shape_len, int elem_type, void** out_val);
typedef void*       (*fn_run)(void* sess, const void* run_opts, const char* const* in_names, const void* const* inputs, size_t in_len, const char* const* out_names, size_t out_len, void** out_vals);
typedef void*       (*fn_get_tensor_data)(void* val, void** out_ptr);
typedef void*       (*fn_get_avail_providers)(char*** out_ptr, int* out_len);
typedef void*       (*fn_release_avail_providers)(char** ptr, int len);
typedef void*       (*fn_append_ep_ov2)(void* opts, const char* const* keys, const char* const* vals, size_t nkeys);
typedef void*       (*fn_append_ep_generic)(void* opts, const char* ep_name, const char* const* keys, const char* const* vals, size_t nkeys);
typedef void*       (*fn_create_cuda_opts)(void** out_opts);
typedef void*       (*fn_update_cuda_opts)(void* cuda_opts, const char* const* keys, const char* const* vals, size_t nkeys);
typedef void*       (*fn_append_ep_cuda2)(void* opts, const void* cuda_opts);
typedef void        (*fn_release_cuda_opts)(void* cuda_opts);

static void* hm_dlopen(const char* path, int global_flag) {
    int flags = RTLD_NOW | (global_flag ? RTLD_GLOBAL : RTLD_LOCAL);
    return dlopen(path, flags);
}

static const char* hm_dlerror(void) {
    const char* e = dlerror();
    return e ? e : "unknown dlerror";
}

static void* hm_dlsym(void* h, const char* sym) {
    return dlsym(h, sym);
}

static const void** hm_ort_init(void* sym_get_base, uint32_t api_ver, const char** out_ver) {
    typedef const hm_ort_api_base* (*fn_get_base)(void);
    fn_get_base get_base = (fn_get_base)sym_get_base;
    const hm_ort_api_base* base = get_base();
    if (!base) return NULL;
    if (out_ver) *out_ver = base->GetVersionString();
    return (const void**)base->GetApi(api_ver);
}

static char* hm_ort_status_str(const void** tbl, int idx_msg, int idx_rel, void* st) {
    if (!st) return NULL;
    const char* msg = ((fn_get_err_msg)tbl[idx_msg])(st);
    char* dup = msg ? strdup(msg) : strdup("unknown ORT error");
    ((fn_release_obj)tbl[idx_rel])(st);
    return dup;
}

static void* hm_ort_create_env(const void** tbl, int idx, int level, const char* logid, void** out_env) {
    return ((fn_create_env)tbl[idx])(level, logid, out_env);
}

static void* hm_ort_create_cpu_mem(const void** tbl, int idx, int alloc_type, int mem_type, void** out_mem) {
    return ((fn_create_cpu_mem)tbl[idx])(alloc_type, mem_type, out_mem);
}

static void* hm_ort_create_sess_opts(const void** tbl, int idx, void** out_opts) {
    return ((fn_create_sess_opts)tbl[idx])(out_opts);
}

static void* hm_ort_set_int_opt(const void** tbl, int idx, void* opts, int val) {
    return ((fn_set_int_opt)tbl[idx])(opts, val);
}

static void* hm_ort_create_session(const void** tbl, int idx, const void* env, const char* path, const void* opts, void** out_sess) {
    return ((fn_create_session)tbl[idx])(env, path, opts, out_sess);
}

static void hm_ort_release(const void** tbl, int idx, void* obj) {
    if (obj) ((fn_release_obj)tbl[idx])(obj);
}

static void* hm_ort_get_meta(const void** tbl, int idx, const void* sess, void** out_meta) {
    return ((fn_get_meta)tbl[idx])(sess, out_meta);
}

static void* hm_ort_get_default_alloc(const void** tbl, int idx, void** out_alloc) {
    return ((fn_get_default_alloc)tbl[idx])(out_alloc);
}

static void* hm_ort_lookup_meta(const void** tbl, int idx_lookup, int idx_free, const void* meta, void* alloc, const char* key, char** out_dup) {
    *out_dup = NULL;
    char* val = NULL;
    void* st = ((fn_lookup_meta)tbl[idx_lookup])(meta, alloc, key, &val);
    if (st) return st;
    if (val) {
        *out_dup = strdup(val);
        ((fn_alloc_free)tbl[idx_free])(alloc, val);
    }
    return NULL;
}

static void* hm_ort_list_providers(const void** tbl, int idx_get, int idx_rel, char** out_csv) {
    *out_csv = NULL;
    char** provs = NULL;
    int len = 0;
    void* st = ((fn_get_avail_providers)tbl[idx_get])(&provs, &len);
    if (st) return st;
    size_t cap = 1;
    for (int i = 0; i < len; i++) {
        if (provs[i]) cap += strlen(provs[i]) + 1;
    }
    char* buf = (char*)malloc(cap);
    if (buf) {
        buf[0] = '\0';
        for (int i = 0; i < len; i++) {
            if (!provs[i]) continue;
            if (buf[0] != '\0') strcat(buf, ",");
            strcat(buf, provs[i]);
        }
        *out_csv = buf;
    }
    void* st2 = ((fn_release_avail_providers)tbl[idx_rel])(provs, len);
    if (st2) ((fn_release_obj)tbl[93])(st2);
    return NULL;
}

static void* hm_ort_append_openvino(const void** tbl, int idx_ov2, int idx_gen, void* opts, const char** keys, const char** vals, size_t nkeys) {
    if (tbl[idx_ov2]) {
        return ((fn_append_ep_ov2)tbl[idx_ov2])(opts, keys, vals, nkeys);
    }
    if (tbl[idx_gen]) {
        return ((fn_append_ep_generic)tbl[idx_gen])(opts, "OpenVINO", keys, vals, nkeys);
    }
    return NULL;
}

static void* hm_ort_append_cuda(const void** tbl, int idx_create, int idx_update, int idx_append, int idx_release, void* sess_opts, const char** keys, const char** vals, size_t nkeys) {
    void* cu_opts = NULL;
    void* st = ((fn_create_cuda_opts)tbl[idx_create])(&cu_opts);
    if (st) return st;
    if (nkeys > 0) {
        st = ((fn_update_cuda_opts)tbl[idx_update])(cu_opts, keys, vals, nkeys);
        if (st) {
            ((fn_release_cuda_opts)tbl[idx_release])(cu_opts);
            return st;
        }
    }
    st = ((fn_append_ep_cuda2)tbl[idx_append])(sess_opts, cu_opts);
    ((fn_release_cuda_opts)tbl[idx_release])(cu_opts);
    return st;
}

// Single-CGO-crossing batched inference hot path (100% thread-safe, zero heap churn).
static void* hm_ort_eval_batch(
    const void** tbl,
    void* session,
    void* mem_info,
    const char* const* in_names,
    const char* const* out_names,
    int64_t batch,
    int64_t tc,
    int64_t num_tiles,
    int64_t seq_seats,
    int64_t seq_len,
    int64_t gd,
    int64_t num_actions,
    float* tile,
    int32_t* seq,
    float* glob,
    float* mask_f,
    float* dst_logits
) {
    fn_create_tensor create_tensor = (fn_create_tensor)tbl[49];
    fn_run run_fn = (fn_run)tbl[9];
    fn_get_tensor_data get_data = (fn_get_tensor_data)tbl[51];
    fn_release_obj rel_val = (fn_release_obj)tbl[96];

    int64_t tile_shape[3] = {batch, tc, num_tiles};
    int64_t seq_shape[3]  = {batch, seq_seats, seq_len};
    int64_t glob_shape[2] = {batch, gd};
    int64_t mask_shape[2] = {batch, num_actions};

    void* t_val = NULL;
    void* s_val = NULL;
    void* g_val = NULL;
    void* m_val = NULL;
    void* out_val = NULL;
    void* st = NULL;

    st = create_tensor(mem_info, tile, (size_t)(batch * tc * num_tiles) * sizeof(float), tile_shape, 3, 1, &t_val);
    if (st) goto cleanup;

    st = create_tensor(mem_info, seq, (size_t)(batch * seq_seats * seq_len) * sizeof(int32_t), seq_shape, 3, 6, &s_val);
    if (st) goto cleanup;

    st = create_tensor(mem_info, glob, (size_t)(batch * gd) * sizeof(float), glob_shape, 2, 1, &g_val);
    if (st) goto cleanup;

    st = create_tensor(mem_info, mask_f, (size_t)(batch * num_actions) * sizeof(float), mask_shape, 2, 1, &m_val);
    if (st) goto cleanup;

    {
        const void* inputs[4] = {t_val, s_val, g_val, m_val};
        st = run_fn(session, NULL, in_names, inputs, 4, out_names, 1, &out_val);
        if (st) goto cleanup;
    }

    {
        void* raw_out = NULL;
        st = get_data(out_val, &raw_out);
        if (st) goto cleanup;
        memcpy(dst_logits, raw_out, (size_t)(batch * num_actions) * sizeof(float));
    }

cleanup:
    if (out_val) rel_val(out_val);
    if (m_val)   rel_val(m_val);
    if (g_val)   rel_val(g_val);
    if (s_val)   rel_val(s_val);
    if (t_val)   rel_val(t_val);
    return st;
}
*/
import "C"

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unsafe"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
)

const (
	ortAPIVersion = 17

	ortLogError = 3

	ortEnableAll = 99

	ortArenaAllocator = 1
	ortMemTypeDefault = 0

	// Verified 0-based function pointer slots in official ONNX Runtime struct OrtApi (v1.17+ append-only ABI).
	idxGetErrorMessage             = 2
	idxCreateEnv                   = 3
	idxCreateSession               = 7
	idxRun                         = 9
	idxCreateSessionOptions        = 10
	idxSetGraphOptLevel            = 23
	idxSetIntraOpNumThreads        = 24
	idxSetInterOpNumThreads        = 25
	idxCreateTensorWithData        = 49
	idxGetTensorMutableData        = 51
	idxCreateCpuMemoryInfo         = 69
	idxAllocatorFree               = 76
	idxGetAllocatorWithDefaultOpts = 78
	idxReleaseEnv                  = 92
	idxReleaseStatus               = 93
	idxReleaseMemoryInfo           = 94
	idxReleaseSession              = 95
	idxReleaseValue                = 96
	idxReleaseSessionOptions       = 100
	idxSessionGetModelMetadata     = 111
	idxLookupCustomMetadataMap     = 116
	idxReleaseModelMetadata        = 118
	idxGetAvailableProviders       = 125
	idxReleaseAvailableProviders   = 126
	idxAppendEPCUDA2               = 204
	idxCreateCUDAOpts              = 205
	idxUpdateCUDAOpts              = 206
	idxReleaseCUDAOpts             = 208
	idxAppendEPGeneric             = 216
	idxAppendEPOpenVINO2           = 275
)

type ortAPI struct {
	handle    unsafe.Pointer
	libPath   string
	version   string
	tbl       *unsafe.Pointer
	providers []string
}

var (
	ortOnce    sync.Once
	sharedORT  *ortAPI
	sharedErr  error
	envOnce    sync.Once
	sharedEnv  unsafe.Pointer
	sharedMem  unsafe.Pointer
	sharedEnvE error
)

func globORTLibs(dir string) []string {
	var out []string
	for _, pat := range []string{"libonnxruntime.so", "libonnxruntime.so.*"} {
		matches, err := filepath.Glob(filepath.Join(dir, pat))
		if err != nil {
			continue
		}
		sort.Strings(matches)
		for _, m := range matches {
			if st, err := os.Stat(m); err == nil && !st.IsDir() {
				out = append(out, m)
			}
		}
	}
	return out
}

func findORTLib() (string, error) {
	candidates := []string{}
	for _, envKey := range []string{"HACHIMITSU_ORT_LIB", "HACHIMITSU_ORT_DLL"} {
		if p := strings.TrimSpace(os.Getenv(envKey)); p != "" {
			candidates = append(candidates, p)
		}
	}
	if exe, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exe)
		candidates = append(candidates, globORTLibs(exeDir)...)
		// Check project-local .conda next to bin/
		projDir := filepath.Dir(exeDir)
		for _, pat := range []string{
			filepath.Join(projDir, ".conda", "lib", "python*", "site-packages", "onnxruntime", "capi"),
			filepath.Join(exeDir, ".conda", "lib", "python*", "site-packages", "onnxruntime", "capi"),
		} {
			if dirs, err := filepath.Glob(pat); err == nil {
				for _, d := range dirs {
					candidates = append(candidates, globORTLibs(d)...)
				}
			}
		}
	}
	candidates = append(candidates, globORTLibs("bin")...)
	if condaPrefix := strings.TrimSpace(os.Getenv("CONDA_PREFIX")); condaPrefix != "" {
		if dirs, err := filepath.Glob(filepath.Join(condaPrefix, "lib", "python*", "site-packages", "onnxruntime", "capi")); err == nil {
			for _, d := range dirs {
				candidates = append(candidates, globORTLibs(d)...)
			}
		}
	}
	if dirs, err := filepath.Glob(filepath.Join(".conda", "lib", "python*", "site-packages", "onnxruntime", "capi")); err == nil {
		for _, d := range dirs {
			candidates = append(candidates, globORTLibs(d)...)
		}
	}
	if home, err := os.UserHomeDir(); err == nil {
		for _, base := range []string{"miniconda3", "anaconda3", "miniforge3"} {
			for _, pat := range []string{
				filepath.Join(home, base, "envs", "*", "lib", "python*", "site-packages", "onnxruntime", "capi"),
				filepath.Join(home, base, "lib", "python*", "site-packages", "onnxruntime", "capi"),
			} {
				if dirs, err := filepath.Glob(pat); err == nil {
					for _, d := range dirs {
						candidates = append(candidates, globORTLibs(d)...)
					}
				}
			}
		}
	}
	candidates = append(candidates, "libonnxruntime.so", "libonnxruntime.so.1")
	for _, c := range candidates {
		if !strings.ContainsRune(c, filepath.Separator) {
			return c, nil
		}
		if st, err := os.Stat(c); err == nil && !st.IsDir() {
			return c, nil
		}
	}
	return "", fmt.Errorf("rlinfer: libonnxruntime.so not found; activate project .conda or set HACHIMITSU_ORT_LIB")
}

func loadORT() (*ortAPI, error) {
	ortOnce.Do(func() {
		libPath, err := findORTLib()
		if err != nil {
			sharedErr = err
			return
		}
		// Preload sibling libonnxruntime_providers_shared.so (and libtbb if present) with RTLD_GLOBAL
		// so OpenVINO / CUDA shared execution providers resolve host symbols cleanly.
		if strings.ContainsRune(libPath, filepath.Separator) {
			dir := filepath.Dir(libPath)
			for _, dep := range []string{"libtbb.so.12", "libonnxruntime_providers_shared.so"} {
				p := filepath.Join(dir, dep)
				if st, err := os.Stat(p); err == nil && !st.IsDir() {
					cp := C.CString(p)
					_ = C.hm_dlopen(cp, 1)
					C.free(unsafe.Pointer(cp))
				}
			}
		}

		cPath := C.CString(libPath)
		defer C.free(unsafe.Pointer(cPath))
		h := C.hm_dlopen(cPath, 1)
		if h == nil {
			sharedErr = fmt.Errorf("rlinfer: dlopen(%s): %s", libPath, C.GoString(C.hm_dlerror()))
			return
		}
		cSym := C.CString("OrtGetApiBase")
		defer C.free(unsafe.Pointer(cSym))
		sym := C.hm_dlsym(h, cSym)
		if sym == nil {
			sharedErr = fmt.Errorf("rlinfer: OrtGetApiBase missing in %s: %s", libPath, C.GoString(C.hm_dlerror()))
			return
		}

		var cVer *C.char
		tbl := C.hm_ort_init(sym, C.uint32_t(ortAPIVersion), &cVer)
		verStr := ""
		if cVer != nil {
			verStr = C.GoString(cVer)
		}
		if tbl == nil {
			sharedErr = fmt.Errorf("rlinfer: OrtApi version %d unsupported by %s (lib version %s)", ortAPIVersion, libPath, verStr)
			return
		}

		api := &ortAPI{
			handle:  h,
			libPath: libPath,
			version: verStr,
			tbl:     tbl,
		}
		var csv *C.char
		if st := C.hm_ort_list_providers(tbl, idxGetAvailableProviders, idxReleaseAvailableProviders, &csv); st == nil && csv != nil {
			raw := C.GoString(csv)
			C.free(unsafe.Pointer(csv))
			if raw != "" {
				api.providers = strings.Split(raw, ",")
			}
		} else if st != nil {
			_ = api.checkStatus(st, "GetAvailableProviders")
		}
		sharedORT = api
	})
	return sharedORT, sharedErr
}

func (a *ortAPI) checkStatus(st unsafe.Pointer, op string) error {
	if st == nil {
		return nil
	}
	cMsg := C.hm_ort_status_str(a.tbl, idxGetErrorMessage, idxReleaseStatus, st)
	msg := C.GoString(cMsg)
	C.free(unsafe.Pointer(cMsg))
	return fmt.Errorf("rlinfer: %s: %s", op, msg)
}

func (a *ortAPI) hasProvider(name string) bool {
	return slices.Contains(a.providers, name)
}

func ensureSharedEnv(api *ortAPI) (unsafe.Pointer, unsafe.Pointer, error) {
	envOnce.Do(func() {
		cLogID := C.CString("hachimitsu")
		defer C.free(unsafe.Pointer(cLogID))
		var env unsafe.Pointer
		st := C.hm_ort_create_env(api.tbl, idxCreateEnv, ortLogError, cLogID, &env)
		if err := api.checkStatus(st, "CreateEnv"); err != nil {
			sharedEnvE = err
			return
		}
		var memInfo unsafe.Pointer
		st = C.hm_ort_create_cpu_mem(api.tbl, idxCreateCpuMemoryInfo, ortArenaAllocator, ortMemTypeDefault, &memInfo)
		if err := api.checkStatus(st, "CreateCpuMemoryInfo"); err != nil {
			C.hm_ort_release(api.tbl, idxReleaseEnv, env)
			sharedEnvE = err
			return
		}
		sharedEnv = env
		sharedMem = memInfo
	})
	return sharedEnv, sharedMem, sharedEnvE
}

func makeCKVPairs(kv [][2]string) (**C.char, **C.char, func()) {
	n := len(kv)
	if n == 0 {
		return nil, nil, func() {}
	}
	ptrSz := unsafe.Sizeof((*C.char)(nil))
	kArr := (**C.char)(C.malloc(C.size_t(n) * C.size_t(ptrSz)))
	vArr := (**C.char)(C.malloc(C.size_t(n) * C.size_t(ptrSz)))
	ks := unsafe.Slice(kArr, n)
	vs := unsafe.Slice(vArr, n)
	for i, pair := range kv {
		ks[i] = C.CString(pair[0])
		vs[i] = C.CString(pair[1])
	}
	cleanup := func() {
		for i := range n {
			C.free(unsafe.Pointer(ks[i]))
			C.free(unsafe.Pointer(vs[i]))
		}
		C.free(unsafe.Pointer(kArr))
		C.free(unsafe.Pointer(vArr))
	}
	return kArr, vArr, cleanup
}

func configureExecutionProvider(api *ortAPI, sessOpts unsafe.Pointer, opts Options, intra int) (string, error) {
	req := resolveProvider(opts)
	if err := ValidateProvider(req); err != nil {
		return "", err
	}

	tryOpenVINO := func(devType string) (string, error) {
		if !api.hasProvider("OpenVINOExecutionProvider") {
			return "", fmt.Errorf("rlinfer: OpenVINOExecutionProvider not available (available: %v)", api.providers)
		}
		kv := [][2]string{
			{"device_type", devType},
			{"precision", "FP32"},
			{"cache_dir", defaultOpenVINOCacheDir(opts.CacheDir)},
			{"num_of_threads", strconv.Itoa(intra)},
			{"enable_opencl_throttling", "false"},
		}
		kArr, vArr, freeKV := makeCKVPairs(kv)
		defer freeKV()
		st := C.hm_ort_append_openvino(api.tbl, idxAppendEPOpenVINO2, idxAppendEPGeneric, sessOpts, kArr, vArr, C.size_t(len(kv)))
		if err := api.checkStatus(st, "AppendExecutionProvider_OpenVINO_V2("+devType+")"); err != nil {
			return "", err
		}
		return "OpenVINO:" + devType, nil
	}

	tryCUDA := func() (string, error) {
		if !api.hasProvider("CUDAExecutionProvider") {
			return "", fmt.Errorf("rlinfer: CUDAExecutionProvider not available (available: %v)", api.providers)
		}
		kv := [][2]string{
			{"device_id", strconv.Itoa(max(0, opts.DeviceID))},
		}
		kArr, vArr, freeKV := makeCKVPairs(kv)
		defer freeKV()
		st := C.hm_ort_append_cuda(api.tbl, idxCreateCUDAOpts, idxUpdateCUDAOpts, idxAppendEPCUDA2, idxReleaseCUDAOpts, sessOpts, kArr, vArr, C.size_t(len(kv)))
		if err := api.checkStatus(st, "AppendExecutionProvider_CUDA_V2"); err != nil {
			return "", err
		}
		return fmt.Sprintf("CUDA:%d", max(0, opts.DeviceID)), nil
	}

	ovGPUDev := "GPU"
	if opts.DeviceID > 0 {
		ovGPUDev = fmt.Sprintf("GPU.%d", opts.DeviceID)
	}

	switch req {
	case "cpu":
		return "CPU", nil
	case "openvino", "openvino-gpu":
		return tryOpenVINO(ovGPUDev)
	case "openvino-cpu":
		return tryOpenVINO("CPU")
	case "cuda":
		return tryCUDA()
	case "auto":
		if api.hasProvider("OpenVINOExecutionProvider") {
			if p, err := tryOpenVINO(ovGPUDev); err == nil {
				return p, nil
			}
		}
		if api.hasProvider("CUDAExecutionProvider") {
			if p, err := tryCUDA(); err == nil {
				return p, nil
			}
		}
		return "CPU", nil
	default:
		return "CPU", nil
	}
}

// Engine holds a thread-safe ONNX Runtime OrtSession for HangzhouActor.
type Engine struct {
	api          *ortAPI
	session      unsafe.Pointer
	memInfo      unsafe.Pointer
	modelPath    string
	modelID      string
	provider     string
	schemaVer    int
	tileChannels int
	globalDim    int
	pool         sync.Pool

	// C-heap allocated input/output names (freed on Close; zero CGO pointer issues).
	cInNames  **C.char
	cOutNames **C.char

	mu     sync.RWMutex
	closed bool
}

type inferScratch struct {
	tile   []float32
	seq    []int32
	glob   []float32
	maskU8 []uint8
	maskF  []float32
	logits []float32
}

// NewEngine loads modelPath into a thread-safe ONNX Runtime session and
// validates that its embedded schema_version matches a supported schema (v1..v3).
func NewEngine(modelPath string, opts Options) (*Engine, error) {
	api, err := loadORT()
	if err != nil {
		return nil, err
	}
	env, memInfo, err := ensureSharedEnv(api)
	if err != nil {
		return nil, err
	}
	absPath, err := filepath.Abs(modelPath)
	if err != nil {
		return nil, err
	}
	if _, err := os.Stat(absPath); err != nil {
		return nil, fmt.Errorf("rlinfer: model %s: %w", absPath, err)
	}

	var sessOpts unsafe.Pointer
	st := C.hm_ort_create_sess_opts(api.tbl, idxCreateSessionOptions, &sessOpts)
	if err := api.checkStatus(st, "CreateSessionOptions"); err != nil {
		return nil, err
	}
	defer C.hm_ort_release(api.tbl, idxReleaseSessionOptions, sessOpts)

	intra := opts.IntraOpThreads
	if intra <= 0 {
		intra = 1
	}
	inter := opts.InterOpThreads
	if inter <= 0 {
		inter = 1
	}
	if err := api.checkStatus(C.hm_ort_set_int_opt(api.tbl, idxSetIntraOpNumThreads, sessOpts, C.int(intra)), "SetIntraOpNumThreads"); err != nil {
		return nil, err
	}
	if err := api.checkStatus(C.hm_ort_set_int_opt(api.tbl, idxSetInterOpNumThreads, sessOpts, C.int(inter)), "SetInterOpNumThreads"); err != nil {
		return nil, err
	}
	if err := api.checkStatus(C.hm_ort_set_int_opt(api.tbl, idxSetGraphOptLevel, sessOpts, ortEnableAll), "SetSessionGraphOptimizationLevel"); err != nil {
		return nil, err
	}

	providerName, err := configureExecutionProvider(api, sessOpts, opts, intra)
	if err != nil {
		return nil, err
	}

	cModelPath := C.CString(absPath)
	defer C.free(unsafe.Pointer(cModelPath))
	var session unsafe.Pointer
	st = C.hm_ort_create_session(api.tbl, idxCreateSession, env, cModelPath, sessOpts, &session)
	if err := api.checkStatus(st, "CreateSession"); err != nil {
		// In auto mode, if GPU provider session creation failed, retry cleanly on CPU.
		if resolveProvider(opts) == "auto" && providerName != "CPU" {
			var cpuOpts unsafe.Pointer
			if st2 := C.hm_ort_create_sess_opts(api.tbl, idxCreateSessionOptions, &cpuOpts); st2 == nil {
				defer C.hm_ort_release(api.tbl, idxReleaseSessionOptions, cpuOpts)
				_ = api.checkStatus(C.hm_ort_set_int_opt(api.tbl, idxSetIntraOpNumThreads, cpuOpts, C.int(intra)), "SetIntraOpNumThreads")
				_ = api.checkStatus(C.hm_ort_set_int_opt(api.tbl, idxSetInterOpNumThreads, cpuOpts, C.int(inter)), "SetInterOpNumThreads")
				_ = api.checkStatus(C.hm_ort_set_int_opt(api.tbl, idxSetGraphOptLevel, cpuOpts, ortEnableAll), "SetSessionGraphOptimizationLevel")
				if st3 := C.hm_ort_create_session(api.tbl, idxCreateSession, env, cModelPath, cpuOpts, &session); st3 == nil {
					providerName = "CPU"
				} else {
					_ = api.checkStatus(st3, "CreateSession(CPU fallback)")
					return nil, err
				}
			} else {
				_ = api.checkStatus(st2, "CreateSessionOptions(CPU fallback)")
				return nil, err
			}
		} else {
			return nil, err
		}
	}

	ptrSz := unsafe.Sizeof((*C.char)(nil))
	cInNames := (**C.char)(C.malloc(4 * C.size_t(ptrSz)))
	inSlice := unsafe.Slice(cInNames, 4)
	inSlice[0] = C.CString("tile")
	inSlice[1] = C.CString("seq")
	inSlice[2] = C.CString("glob")
	inSlice[3] = C.CString("mask")

	cOutNames := (**C.char)(C.malloc(1 * C.size_t(ptrSz)))
	outSlice := unsafe.Slice(cOutNames, 1)
	outSlice[0] = C.CString("logits")

	eng := &Engine{
		api:       api,
		session:   session,
		memInfo:   memInfo,
		modelPath: absPath,
		provider:  providerName,
		cInNames:  cInNames,
		cOutNames: cOutNames,
	}
	eng.pool.New = func() any {
		return &inferScratch{
			tile:   make([]float32, rlfeat.TileFeatSize),
			seq:    make([]int32, rlfeat.SeqFeatSize),
			glob:   make([]float32, rlfeat.GlobalDim),
			maskU8: make([]uint8, rlfeat.NumActions),
			maskF:  make([]float32, rlfeat.NumActions),
			logits: make([]float32, rlfeat.NumActions),
		}
	}

	if err := eng.readAndVerifyMetadata(opts.SkipSchemaCheck); err != nil {
		eng.Close()
		return nil, err
	}

	var dummy mathai.Counts
	_ = mathai.EvaluateHand13(&dummy, 0)
	return eng, nil
}

func (e *Engine) readAndVerifyMetadata(skipCheck bool) error {
	var meta unsafe.Pointer
	if err := e.api.checkStatus(C.hm_ort_get_meta(e.api.tbl, idxSessionGetModelMetadata, e.session, &meta), "SessionGetModelMetadata"); err != nil {
		return err
	}
	defer C.hm_ort_release(e.api.tbl, idxReleaseModelMetadata, meta)

	var alloc unsafe.Pointer
	if err := e.api.checkStatus(C.hm_ort_get_default_alloc(e.api.tbl, idxGetAllocatorWithDefaultOpts, &alloc), "GetAllocatorWithDefaultOptions"); err != nil {
		return err
	}

	lookup := func(key string) (string, bool, error) {
		ck := C.CString(key)
		defer C.free(unsafe.Pointer(ck))
		var out *C.char
		st := C.hm_ort_lookup_meta(e.api.tbl, idxLookupCustomMetadataMap, idxAllocatorFree, meta, alloc, ck, &out)
		if err := e.api.checkStatus(st, "ModelMetadataLookupCustomMetadataMap"); err != nil {
			return "", false, err
		}
		if out == nil {
			return "", false, nil
		}
		s := C.GoString(out)
		C.free(unsafe.Pointer(out))
		return s, true, nil
	}

	if id, ok, err := lookup("model_id"); err == nil && ok {
		e.modelID = id
	}
	verStr, ok, err := lookup("schema_version")
	if err != nil {
		return err
	}
	if ok {
		v, err := strconv.Atoi(verStr)
		if err != nil {
			return fmt.Errorf("rlinfer: invalid schema_version metadata %q", verStr)
		}
		e.schemaVer = v
	}

	if !skipCheck {
		tc, gd, ok := schemaDims(e.schemaVer)
		if !ok {
			return fmt.Errorf("rlinfer: model %s schema_version=%d unsupported (supported: v1..v%d)",
				e.modelPath, e.schemaVer, rlfeat.FeatureSchemaVersion)
		}
		e.tileChannels = tc
		e.globalDim = gd
		checkIntMeta := func(key string, want int) error {
			if s, found, err := lookup(key); err != nil {
				return err
			} else if found {
				got, convErr := strconv.Atoi(s)
				if convErr != nil || got != want {
					return fmt.Errorf("rlinfer: model %s metadata %s=%q mismatch (want %d)", e.modelPath, key, s, want)
				}
			}
			return nil
		}
		for _, chk := range []struct {
			k string
			w int
		}{
			{"tile_channels", e.tileChannels},
			{"global_dim", e.globalDim},
			{"num_actions", rlfeat.NumActions},
			{"seq_seats", rlfeat.SeqSeats},
			{"seq_len", rlfeat.SeqLen},
		} {
			if err := checkIntMeta(chk.k, chk.w); err != nil {
				return err
			}
		}
	} else if tc, gd, ok := schemaDims(e.schemaVer); ok {
		e.tileChannels = tc
		e.globalDim = gd
	} else {
		e.tileChannels = rlfeat.TileChannels
		e.globalDim = rlfeat.GlobalDim
	}
	return nil
}

// SchemaVersion returns the loaded ONNX model's feature schema version (1, 2, or 3).
func (e *Engine) SchemaVersion() int { return e.schemaVer }

// Provider returns the active ONNX Runtime execution provider (e.g. "CPU", "OpenVINO:GPU", "CUDA:0").
func (e *Engine) Provider() string { return e.provider }

// TileChannels returns the expected input tile channels (72 for v1, 80 for v2, 96 for v3).
func (e *Engine) TileChannels() int {
	if e.tileChannels > 0 {
		return e.tileChannels
	}
	return rlfeat.TileChannels
}

// GlobalDim returns the expected input global vector dimension (96 for v1/v2, 152 for v3).
func (e *Engine) GlobalDim() int {
	if e.globalDim > 0 {
		return e.globalDim
	}
	return rlfeat.GlobalDim
}

// Summary returns a concise description of the loaded ONNX model and ORT runtime.
func (e *Engine) Summary() string {
	return fmt.Sprintf("ORT %s [%s] | model=%s (id=%s schema=v%d %dch/%dg)",
		e.api.version, e.provider, filepath.Base(e.modelPath), e.modelID, e.schemaVer, e.TileChannels(), e.GlobalDim())
}

// Close releases the ONNX Runtime session and C string allocations. Safe to call multiple times.
func (e *Engine) Close() {
	if e == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return
	}
	e.closed = true
	if e.session != nil {
		C.hm_ort_release(e.api.tbl, idxReleaseSession, e.session)
		e.session = nil
	}
	if e.cInNames != nil {
		inSlice := unsafe.Slice(e.cInNames, 4)
		for i := range 4 {
			C.free(unsafe.Pointer(inSlice[i]))
		}
		C.free(unsafe.Pointer(e.cInNames))
		e.cInNames = nil
	}
	if e.cOutNames != nil {
		outSlice := unsafe.Slice(e.cOutNames, 1)
		C.free(unsafe.Pointer(outSlice[0]))
		C.free(unsafe.Pointer(e.cOutNames))
		e.cOutNames = nil
	}
}

// EvalRawBatch runs batched ONNX inference on pre-encoded flat buffers for B samples
// and writes [B * NumActions] logits into dstLogits. Thread-safe.
func (e *Engine) EvalRawBatch(
	batch int,
	tile []float32,
	seq []int32,
	glob []float32,
	maskF []float32,
	dstLogits []float32,
) error {
	if batch <= 0 {
		return nil
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.session == nil {
		return fmt.Errorf("rlinfer: engine closed")
	}

	tc := e.TileChannels()
	gd := e.GlobalDim()
	tileFeatSize := tc * rlfeat.NumTiles
	if len(tile) < batch*tileFeatSize {
		return fmt.Errorf("rlinfer: tile buffer too short (%d < %d)", len(tile), batch*tileFeatSize)
	}
	if len(seq) < batch*rlfeat.SeqFeatSize {
		return fmt.Errorf("rlinfer: seq buffer too short (%d < %d)", len(seq), batch*rlfeat.SeqFeatSize)
	}
	if len(glob) < batch*gd {
		return fmt.Errorf("rlinfer: glob buffer too short (%d < %d)", len(glob), batch*gd)
	}
	if len(maskF) < batch*rlfeat.NumActions || len(dstLogits) < batch*rlfeat.NumActions {
		return fmt.Errorf("rlinfer: mask/logits buffer too short for batch=%d", batch)
	}
	if batch > 1 && tc < rlfeat.TileChannels && len(tile) == batch*rlfeat.TileFeatSize {
		packed := make([]float32, batch*tileFeatSize)
		for i := range batch {
			copy(packed[i*tileFeatSize:(i+1)*tileFeatSize], tile[i*rlfeat.TileFeatSize:i*rlfeat.TileFeatSize+tileFeatSize])
		}
		tile = packed
	}
	if batch > 1 && gd < rlfeat.GlobalDim && len(glob) == batch*rlfeat.GlobalDim {
		packed := make([]float32, batch*gd)
		for i := range batch {
			copy(packed[i*gd:(i+1)*gd], glob[i*rlfeat.GlobalDim:i*rlfeat.GlobalDim+gd])
		}
		glob = packed
	}

	st := C.hm_ort_eval_batch(
		e.api.tbl,
		e.session,
		e.memInfo,
		e.cInNames,
		e.cOutNames,
		C.int64_t(batch),
		C.int64_t(tc),
		C.int64_t(rlfeat.NumTiles),
		C.int64_t(rlfeat.SeqSeats),
		C.int64_t(rlfeat.SeqLen),
		C.int64_t(gd),
		C.int64_t(rlfeat.NumActions),
		(*C.float)(unsafe.Pointer(&tile[0])),
		(*C.int32_t)(unsafe.Pointer(&seq[0])),
		(*C.float)(unsafe.Pointer(&glob[0])),
		(*C.float)(unsafe.Pointer(&maskF[0])),
		(*C.float)(unsafe.Pointer(&dstLogits[0])),
	)
	return e.api.checkStatus(st, "EvalRawBatch")
}

// Decide encodes GameView v using internal/rlfeat, runs in-process ONNX inference,
// applies exact legal masking, and returns a guaranteed-legal mathai.Action.
func (e *Engine) Decide(v *mathai.GameView) (mathai.Action, error) {
	sc := e.pool.Get().(*inferScratch)
	defer e.pool.Put(sc)

	rlfeat.EncodeActor(v, sc.tile, sc.seq, sc.glob, sc.maskU8)
	for i := range rlfeat.NumActions {
		if sc.maskU8[i] != 0 {
			sc.maskF[i] = 1.0
		} else {
			sc.maskF[i] = 0.0
		}
	}
	tileSlice := sc.tile[:e.TileChannels()*rlfeat.NumTiles]
	globSlice := sc.glob[:e.GlobalDim()]
	if err := e.EvalRawBatch(1, tileSlice, sc.seq, globSlice, sc.maskF, sc.logits); err != nil {
		return mathai.Action{}, err
	}
	bestID := rlfeat.SelectMaskedArgmax(sc.logits, sc.maskU8)
	act, ok := rlfeat.IDToAction(v, bestID)
	if !ok {
		return fallbackLegalAction(v, sc.maskU8), nil
	}
	return act, nil
}
