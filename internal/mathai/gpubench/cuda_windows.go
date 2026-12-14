//go:build windows

package gpubench

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"unsafe"

	_ "embed"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
)

//go:embed kernel.cu
var kernelSource string

const (
	cuDeviceAttrComputeCapMajor = 75
	cuDeviceAttrComputeCapMinor = 76
	cuDeviceAttrMultiprocessor  = 16
	cuDeviceAttrL2CacheSize     = 38
)

type cudaAPI struct {
	dll                 *syscall.LazyDLL
	cuInit              *syscall.LazyProc
	cuDeviceGetCount    *syscall.LazyProc
	cuDeviceGet         *syscall.LazyProc
	cuDeviceGetName     *syscall.LazyProc
	cuDeviceGetAttr     *syscall.LazyProc
	cuCtxCreate         *syscall.LazyProc
	cuCtxDestroy        *syscall.LazyProc
	cuCtxSetCurrent     *syscall.LazyProc
	cuCtxSynchronize    *syscall.LazyProc
	cuMemAlloc          *syscall.LazyProc
	cuMemFree           *syscall.LazyProc
	cuMemcpyHtoD        *syscall.LazyProc
	cuMemcpyDtoH        *syscall.LazyProc
	cuModuleLoadData    *syscall.LazyProc
	cuModuleUnload      *syscall.LazyProc
	cuModuleGetFunction *syscall.LazyProc
	cuFuncGetAttribute  *syscall.LazyProc
	cuLaunchKernel      *syscall.LazyProc
}

type nvrtcAPI struct {
	dll                 *syscall.LazyDLL
	nvrtcCreateProgram  *syscall.LazyProc
	nvrtcCompileProgram *syscall.LazyProc
	nvrtcDestroyProgram *syscall.LazyProc
	nvrtcGetLogSize     *syscall.LazyProc
	nvrtcGetLog         *syscall.LazyProc
	nvrtcGetPTXSize     *syscall.LazyProc
	nvrtcGetPTX         *syscall.LazyProc
	nvrtcGetCUBINSize   *syscall.LazyProc
	nvrtcGetCUBIN       *syscall.LazyProc
}

func loadCUDA() (*cudaAPI, error) {
	dll := syscall.NewLazyDLL("nvcuda.dll")
	if err := dll.Load(); err != nil {
		return nil, fmt.Errorf("load nvcuda.dll: %w", err)
	}
	return &cudaAPI{
		dll:                 dll,
		cuInit:              dll.NewProc("cuInit"),
		cuDeviceGetCount:    dll.NewProc("cuDeviceGetCount"),
		cuDeviceGet:         dll.NewProc("cuDeviceGet"),
		cuDeviceGetName:     dll.NewProc("cuDeviceGetName"),
		cuDeviceGetAttr:     dll.NewProc("cuDeviceGetAttribute"),
		cuCtxCreate:         dll.NewProc("cuCtxCreate_v2"),
		cuCtxDestroy:        dll.NewProc("cuCtxDestroy_v2"),
		cuCtxSetCurrent:     dll.NewProc("cuCtxSetCurrent"),
		cuCtxSynchronize:    dll.NewProc("cuCtxSynchronize"),
		cuMemAlloc:          dll.NewProc("cuMemAlloc_v2"),
		cuMemFree:           dll.NewProc("cuMemFree_v2"),
		cuMemcpyHtoD:        dll.NewProc("cuMemcpyHtoD_v2"),
		cuMemcpyDtoH:        dll.NewProc("cuMemcpyDtoH_v2"),
		cuModuleLoadData:    dll.NewProc("cuModuleLoadData"),
		cuModuleUnload:      dll.NewProc("cuModuleUnload"),
		cuModuleGetFunction: dll.NewProc("cuModuleGetFunction"),
		cuFuncGetAttribute:  dll.NewProc("cuFuncGetAttribute"),
		cuLaunchKernel:      dll.NewProc("cuLaunchKernel"),
	}, nil
}

func findNVRTCPath() (string, error) {
	candidates := []string{}
	if dir := strings.TrimSpace(os.Getenv("HACHIMITSU_NVRTC_DIR")); dir != "" {
		candidates = append(candidates, dir)
	}
	if cudaPath := strings.TrimSpace(os.Getenv("CUDA_PATH")); cudaPath != "" {
		candidates = append(candidates, filepath.Join(cudaPath, "bin"))
	}
	if home, err := os.UserHomeDir(); err == nil {
		for _, base := range []string{"miniconda3", "anaconda3"} {
			envGlob := filepath.Join(home, base, "envs", "*", "Lib", "site-packages", "torch", "lib")
			if matches, err := filepath.Glob(envGlob); err == nil {
				candidates = append(candidates, matches...)
			}
			candidates = append(candidates, filepath.Join(home, base, "Lib", "site-packages", "torch", "lib"))
		}
	}
	if cudaDirs, err := filepath.Glob(`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin`); err == nil {
		candidates = append(candidates, cudaDirs...)
	}

	for _, dir := range candidates {
		if matches, err := filepath.Glob(filepath.Join(dir, "nvrtc64_*.dll")); err == nil {
			for _, m := range matches {
				if strings.HasSuffix(strings.ToLower(m), ".alt.dll") {
					continue
				}
				return m, nil
			}
		}
	}
	return "", fmt.Errorf("nvrtc64_*.dll not found; set HACHIMITSU_NVRTC_DIR to directory containing nvrtc64_120_0.dll")
}

func loadNVRTC() (*nvrtcAPI, string, error) {
	p, err := findNVRTCPath()
	if err != nil {
		return nil, "", err
	}
	k32 := syscall.NewLazyDLL("kernel32.dll")
	setDllDir := k32.NewProc("SetDllDirectoryW")
	dirPtr, _ := syscall.UTF16PtrFromString(filepath.Dir(p))
	_, _, _ = setDllDir.Call(uintptr(unsafe.Pointer(dirPtr)))

	dll := syscall.NewLazyDLL(p)
	if err := dll.Load(); err != nil {
		return nil, p, fmt.Errorf("load %s: %w", p, err)
	}
	return &nvrtcAPI{
		dll:                 dll,
		nvrtcCreateProgram:  dll.NewProc("nvrtcCreateProgram"),
		nvrtcCompileProgram: dll.NewProc("nvrtcCompileProgram"),
		nvrtcDestroyProgram: dll.NewProc("nvrtcDestroyProgram"),
		nvrtcGetLogSize:     dll.NewProc("nvrtcGetProgramLogSize"),
		nvrtcGetLog:         dll.NewProc("nvrtcGetProgramLog"),
		nvrtcGetPTXSize:     dll.NewProc("nvrtcGetPTXSize"),
		nvrtcGetPTX:         dll.NewProc("nvrtcGetPTX"),
		nvrtcGetCUBINSize:   dll.NewProc("nvrtcGetCUBINSize"),
		nvrtcGetCUBIN:       dll.NewProc("nvrtcGetCUBIN"),
	}, p, nil
}

func gpuCacheDir() string {
	base := os.Getenv("LOCALAPPDATA")
	if base == "" {
		base = os.TempDir()
	}
	dir := filepath.Join(base, "hachimitsu-gpu-cache")
	_ = os.MkdirAll(dir, 0o755)
	return dir
}

func loadOrBuildTables() (suit []uint64, honor []uint64) {
	dir := gpuCacheDir()
	suitPath := filepath.Join(dir, "suit_table_v1.bin")
	honorPath := filepath.Join(dir, "honor_table_v1.bin")

	readU64 := func(path string, wantLen int) ([]uint64, bool) {
		raw, err := os.ReadFile(path)
		if err != nil || len(raw) != wantLen*8 {
			return nil, false
		}
		out := make([]uint64, wantLen)
		for i := range wantLen {
			out[i] = binary.LittleEndian.Uint64(raw[i*8:])
		}
		return out, true
	}
	writeU64 := func(path string, data []uint64) {
		raw := make([]byte, len(data)*8)
		for i, v := range data {
			binary.LittleEndian.PutUint64(raw[i*8:], v)
		}
		_ = os.WriteFile(path, raw, 0o644)
	}

	var ok bool
	honor, ok = readU64(honorPath, 15625)
	if !ok {
		honor = mathai.ExportPackedHonorTable()
		writeU64(honorPath, honor)
	}
	suit, ok = readU64(suitPath, 1953125)
	if !ok {
		suit = mathai.ExportPackedSuitTable()
		writeU64(suitPath, suit)
	}
	return suit, honor
}

func cstr(s string) []byte {
	b := make([]byte, len(s)+1)
	copy(b, s)
	return b
}

func compileKernelCached(major, minor int) ([]byte, string, error) {
	sum := sha256.Sum256([]byte(kernelSource + "|v8-0.1.0"))
	hashHex := hex.EncodeToString(sum[:8])
	arch := fmt.Sprintf("sm_%d%d", major, minor)
	cachePath := filepath.Join(gpuCacheDir(), fmt.Sprintf("kernel_%s_%s.bin", hashHex, arch))
	if raw, err := os.ReadFile(cachePath); err == nil && len(raw) > 64 {
		return raw, arch + " (cached)", nil
	}

	nvrtc, dllPath, err := loadNVRTC()
	if err != nil {
		return nil, "", err
	}

	tryCompile := func(targetArch string, wantCUBIN bool) ([]byte, error) {
		srcC := cstr(kernelSource)
		nameC := cstr("kernel.cu")
		var prog uintptr
		r, _, _ := nvrtc.nvrtcCreateProgram.Call(
			uintptr(unsafe.Pointer(&prog)),
			uintptr(unsafe.Pointer(&srcC[0])),
			uintptr(unsafe.Pointer(&nameC[0])),
			0, 0, 0,
		)
		if r != 0 {
			return nil, fmt.Errorf("nvrtcCreateProgram err=%d (dll=%s)", r, dllPath)
		}
		defer nvrtc.nvrtcDestroyProgram.Call(uintptr(unsafe.Pointer(&prog)))

		opt1 := cstr("--gpu-architecture=" + targetArch)
		opt2 := cstr("--std=c++17")
		opt3 := cstr("--maxrregcount=96")
		opts := [3]*byte{&opt1[0], &opt2[0], &opt3[0]}
		nOpts := uintptr(2)
		if wantCUBIN {
			nOpts = 3
		}
		r, _, _ = nvrtc.nvrtcCompileProgram.Call(prog, nOpts, uintptr(unsafe.Pointer(&opts[0])))
		if r != 0 {
			var logSize uintptr
			_, _, _ = nvrtc.nvrtcGetLogSize.Call(prog, uintptr(unsafe.Pointer(&logSize)))
			logStr := ""
			if logSize > 1 {
				buf := make([]byte, logSize)
				_, _, _ = nvrtc.nvrtcGetLog.Call(prog, uintptr(unsafe.Pointer(&buf[0])))
				logStr = string(buf[:logSize-1])
			}
			return nil, fmt.Errorf("nvrtcCompileProgram(%s) err=%d:\n%s", targetArch, r, logStr)
		}

		if wantCUBIN && nvrtc.nvrtcGetCUBINSize.Find() == nil {
			var sz uintptr
			r, _, _ = nvrtc.nvrtcGetCUBINSize.Call(prog, uintptr(unsafe.Pointer(&sz)))
			if r == 0 && sz > 0 {
				bin := make([]byte, sz)
				r, _, _ = nvrtc.nvrtcGetCUBIN.Call(prog, uintptr(unsafe.Pointer(&bin[0])))
				if r == 0 {
					return bin, nil
				}
			}
		}
		var sz uintptr
		r, _, _ = nvrtc.nvrtcGetPTXSize.Call(prog, uintptr(unsafe.Pointer(&sz)))
		if r != 0 || sz == 0 {
			return nil, fmt.Errorf("nvrtcGetPTXSize err=%d", r)
		}
		ptx := make([]byte, sz)
		r, _, _ = nvrtc.nvrtcGetPTX.Call(prog, uintptr(unsafe.Pointer(&ptx[0])))
		if r != 0 {
			return nil, fmt.Errorf("nvrtcGetPTX err=%d", r)
		}
		return ptx, nil
	}

	img, err := tryCompile(arch, true)
	if err != nil {
		ptxArch := "compute_89"
		if major < 8 {
			ptxArch = fmt.Sprintf("compute_%d%d", major, minor)
		}
		img2, err2 := tryCompile(ptxArch, false)
		if err2 != nil {
			return nil, "", fmt.Errorf("%v\nfallback(%s): %v", err, ptxArch, err2)
		}
		img = img2
		arch = ptxArch + "->JIT"
	}
	_ = os.WriteFile(cachePath, img, 0o644)
	return img, arch, nil
}

// Engine holds a live CUDA context, L2-resident DP tables, and compiled V8 kernels.
type Engine struct {
	cu         *cudaAPI
	dev        int32
	ctx        uintptr
	mod        uintptr
	fnSim      uintptr
	fnEval     uintptr
	dSuit      uintptr
	dHonor     uintptr
	deviceName string
	archInfo   string
	smCount    int
	l2Bytes    int
	closed     bool
}

// NewEngine initializes the CUDA GPU, uploads the 15.75 MB exact suit+honor DP tables,
// and loads the compiled pure-V8 warp-cooperative kernels.
func NewEngine(deviceOrdinal int) (*Engine, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	cu, err := loadCUDA()
	if err != nil {
		return nil, err
	}
	if r, _, _ := cu.cuInit.Call(0); r != 0 {
		return nil, fmt.Errorf("cuInit failed: err=%d", r)
	}
	var count int32
	if r, _, _ := cu.cuDeviceGetCount.Call(uintptr(unsafe.Pointer(&count))); r != 0 || count <= 0 {
		return nil, fmt.Errorf("cuDeviceGetCount failed: err=%d count=%d", r, count)
	}
	if deviceOrdinal < 0 || int32(deviceOrdinal) >= count {
		return nil, fmt.Errorf("invalid GPU device %d (available: %d)", deviceOrdinal, count)
	}
	var dev int32
	if r, _, _ := cu.cuDeviceGet.Call(uintptr(unsafe.Pointer(&dev)), uintptr(deviceOrdinal)); r != 0 {
		return nil, fmt.Errorf("cuDeviceGet(%d) failed: err=%d", deviceOrdinal, r)
	}
	nameBuf := make([]byte, 128)
	_, _, _ = cu.cuDeviceGetName.Call(uintptr(unsafe.Pointer(&nameBuf[0])), uintptr(len(nameBuf)), uintptr(dev))
	devName := strings.TrimRight(string(nameBuf), "\x00")

	getAttr := func(attr int32) int {
		var v int32
		_, _, _ = cu.cuDeviceGetAttr.Call(uintptr(unsafe.Pointer(&v)), uintptr(attr), uintptr(dev))
		return int(v)
	}
	major := getAttr(cuDeviceAttrComputeCapMajor)
	minor := getAttr(cuDeviceAttrComputeCapMinor)
	smCount := getAttr(cuDeviceAttrMultiprocessor)
	l2Bytes := getAttr(cuDeviceAttrL2CacheSize)

	img, archInfo, err := compileKernelCached(major, minor)
	if err != nil {
		return nil, err
	}

	var ctx uintptr
	if r, _, _ := cu.cuCtxCreate.Call(uintptr(unsafe.Pointer(&ctx)), 0, uintptr(dev)); r != 0 {
		return nil, fmt.Errorf("cuCtxCreate failed: err=%d", r)
	}

	var mod uintptr
	if r, _, _ := cu.cuModuleLoadData.Call(uintptr(unsafe.Pointer(&mod)), uintptr(unsafe.Pointer(&img[0]))); r != 0 {
		_, _, _ = cu.cuCtxDestroy.Call(ctx)
		return nil, fmt.Errorf("cuModuleLoadData failed: err=%d", r)
	}

	getFn := func(name string) (uintptr, error) {
		var fn uintptr
		nc := cstr(name)
		if r, _, _ := cu.cuModuleGetFunction.Call(uintptr(unsafe.Pointer(&fn)), mod, uintptr(unsafe.Pointer(&nc[0]))); r != 0 {
			return 0, fmt.Errorf("cuModuleGetFunction(%s) failed: err=%d", name, r)
		}
		return fn, nil
	}
	fnSim, err := getFn("sim_matches_kernel")
	if err != nil {
		_, _, _ = cu.cuModuleUnload.Call(mod)
		_, _, _ = cu.cuCtxDestroy.Call(ctx)
		return nil, err
	}
	fnEval, err := getFn("eval_views_kernel")
	if err != nil {
		_, _, _ = cu.cuModuleUnload.Call(mod)
		_, _, _ = cu.cuCtxDestroy.Call(ctx)
		return nil, err
	}

	suit, honor := loadOrBuildTables()
	var dSuit, dHonor uintptr
	suitBytes := uintptr(len(suit) * 8)
	honorBytes := uintptr(len(honor) * 8)
	if r, _, _ := cu.cuMemAlloc.Call(uintptr(unsafe.Pointer(&dSuit)), suitBytes); r != 0 {
		_, _, _ = cu.cuModuleUnload.Call(mod)
		_, _, _ = cu.cuCtxDestroy.Call(ctx)
		return nil, fmt.Errorf("cuMemAlloc(suit) failed: err=%d", r)
	}
	if r, _, _ := cu.cuMemAlloc.Call(uintptr(unsafe.Pointer(&dHonor)), honorBytes); r != 0 {
		_, _, _ = cu.cuMemFree.Call(dSuit)
		_, _, _ = cu.cuModuleUnload.Call(mod)
		_, _, _ = cu.cuCtxDestroy.Call(ctx)
		return nil, fmt.Errorf("cuMemAlloc(honor) failed: err=%d", r)
	}
	if r, _, _ := cu.cuMemcpyHtoD.Call(dSuit, uintptr(unsafe.Pointer(&suit[0])), suitBytes); r != 0 {
		_, _, _ = cu.cuMemFree.Call(dHonor)
		_, _, _ = cu.cuMemFree.Call(dSuit)
		_, _, _ = cu.cuModuleUnload.Call(mod)
		_, _, _ = cu.cuCtxDestroy.Call(ctx)
		return nil, fmt.Errorf("cuMemcpyHtoD(suit) failed: err=%d", r)
	}
	if r, _, _ := cu.cuMemcpyHtoD.Call(dHonor, uintptr(unsafe.Pointer(&honor[0])), honorBytes); r != 0 {
		_, _, _ = cu.cuMemFree.Call(dHonor)
		_, _, _ = cu.cuMemFree.Call(dSuit)
		_, _, _ = cu.cuModuleUnload.Call(mod)
		_, _, _ = cu.cuCtxDestroy.Call(ctx)
		return nil, fmt.Errorf("cuMemcpyHtoD(honor) failed: err=%d", r)
	}

	return &Engine{
		cu:         cu,
		dev:        dev,
		ctx:        ctx,
		mod:        mod,
		fnSim:      fnSim,
		fnEval:     fnEval,
		dSuit:      dSuit,
		dHonor:     dHonor,
		deviceName: devName,
		archInfo:   archInfo,
		smCount:    smCount,
		l2Bytes:    l2Bytes,
	}, nil
}

func (e *Engine) DeviceSummary() string {
	return fmt.Sprintf("%s (%s, %d SMs, %.0f MB L2)", e.deviceName, e.archInfo, e.smCount, float64(e.l2Bytes)/(1024*1024))
}

func (e *Engine) KernelStats() string {
	if e == nil || e.closed || e.cu == nil {
		return "kernel statistics unavailable: no open CUDA context"
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := e.bindCtx(); err != nil {
		return fmt.Sprintf("kernel statistics unavailable: %v", err)
	}
	// CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK=0, SHARED_SIZE_BYTES=1, LOCAL_SIZE_BYTES=2, NUM_REGS=4
	var values [2][4]int32
	for i, fn := range [...]uintptr{e.fnSim, e.fnEval} {
		for j, attr := range [...]uintptr{4, 1, 2, 0} {
			if r, _, _ := e.cu.cuFuncGetAttribute.Call(uintptr(unsafe.Pointer(&values[i][j])), attr, fn); r != 0 {
				return fmt.Sprintf("kernel statistics unavailable: cuFuncGetAttribute(kernel=%d, attr=%d): %d", i, attr, r)
			}
		}
	}
	return fmt.Sprintf("sim(regs=%d shmem=%dB local=%dB maxThr=%d) eval(regs=%d shmem=%dB local=%dB maxThr=%d)",
		values[0][0], values[0][1], values[0][2], values[0][3],
		values[1][0], values[1][1], values[1][2], values[1][3])
}

func (e *Engine) bindCtx() error {
	if r, _, _ := e.cu.cuCtxSetCurrent.Call(e.ctx); r != 0 {
		return fmt.Errorf("cuCtxSetCurrent failed: err=%d", r)
	}
	return nil
}

// Close releases GPU memory, module, and CUDA context.
func (e *Engine) Close() {
	if e == nil || e.closed {
		return
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	e.closed = true
	_ = e.bindCtx()
	if e.dHonor != 0 {
		_, _, _ = e.cu.cuMemFree.Call(e.dHonor)
	}
	if e.dSuit != 0 {
		_, _, _ = e.cu.cuMemFree.Call(e.dSuit)
	}
	if e.mod != 0 {
		_, _, _ = e.cu.cuModuleUnload.Call(e.mod)
	}
	if e.ctx != 0 {
		_, _, _ = e.cu.cuCtxDestroy.Call(e.ctx)
	}
}

// EvalViews evaluates a batch of serialized GpuViews with the V8 solver on GPU.
func (e *Engine) EvalViews(views []GpuView) ([]GpuAction, error) {
	if len(views) == 0 {
		return nil, nil
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := e.bindCtx(); err != nil {
		return nil, err
	}

	viewBytes := uintptr(len(views)) * unsafe.Sizeof(GpuView{})
	actBytes := uintptr(len(views)) * unsafe.Sizeof(GpuAction{})

	var dViews, dActs uintptr
	if r, _, _ := e.cu.cuMemAlloc.Call(uintptr(unsafe.Pointer(&dViews)), viewBytes); r != 0 {
		return nil, fmt.Errorf("cuMemAlloc(views) err=%d", r)
	}
	defer e.cu.cuMemFree.Call(dViews)
	if r, _, _ := e.cu.cuMemAlloc.Call(uintptr(unsafe.Pointer(&dActs)), actBytes); r != 0 {
		return nil, fmt.Errorf("cuMemAlloc(acts) err=%d", r)
	}
	defer e.cu.cuMemFree.Call(dActs)

	if r, _, _ := e.cu.cuMemcpyHtoD.Call(dViews, uintptr(unsafe.Pointer(&views[0])), viewBytes); r != 0 {
		return nil, fmt.Errorf("cuMemcpyHtoD(views) err=%d", r)
	}

	n32 := int32(len(views))
	args := [5]unsafe.Pointer{
		unsafe.Pointer(&e.dSuit),
		unsafe.Pointer(&e.dHonor),
		unsafe.Pointer(&dViews),
		unsafe.Pointer(&n32),
		unsafe.Pointer(&dActs),
	}
	block := uint32(32)
	grid := uint32(len(views))
	if r, _, _ := e.cu.cuLaunchKernel.Call(
		e.fnEval, uintptr(grid), 1, 1, uintptr(block), 1, 1, 0, 0,
		uintptr(unsafe.Pointer(&args[0])), 0,
	); r != 0 {
		return nil, fmt.Errorf("cuLaunchKernel(eval) err=%d", r)
	}
	if r, _, _ := e.cu.cuCtxSynchronize.Call(); r != 0 {
		return nil, fmt.Errorf("cuCtxSynchronize(eval) err=%d", r)
	}

	acts := make([]GpuAction, len(views))
	if r, _, _ := e.cu.cuMemcpyDtoH.Call(uintptr(unsafe.Pointer(&acts[0])), dActs, actBytes); r != 0 {
		return nil, fmt.Errorf("cuMemcpyDtoH(acts) err=%d", r)
	}
	return acts, nil
}

// RunMatchesBatch executes independent matches on GPU in WDDM-safe chunks.
// mode == 0: 4x V8 self-play (1 match per seed).
// mode == 1: 2v2 duplicate (2 matches per seed; lane 0 = [V8, B, V8, B], lane 1 = [B, V8, B, V8]).
func (e *Engine) RunMatchesBatch(baseSeed, seedStride uint64, numSeeds int, mode int32, policyB PolicyKind, cfg GpuRuleConfig, batchSeeds int) ([]GpuMatchOut, error) {
	if numSeeds <= 0 {
		return nil, nil
	}
	if seedStride == 0 {
		seedStride = 1
	}
	lanesPerSeed := 1
	if mode == 1 {
		lanesPerSeed = 2
	}
	if batchSeeds <= 0 {
		batchSeeds = 16384 / lanesPerSeed
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := e.bindCtx(); err != nil {
		return nil, err
	}

	maxChunkThreads := min(numSeeds, batchSeeds) * lanesPerSeed
	outBufBytes := uintptr(maxChunkThreads) * unsafe.Sizeof(GpuMatchOut{})
	var dOut uintptr
	if r, _, _ := e.cu.cuMemAlloc.Call(uintptr(unsafe.Pointer(&dOut)), outBufBytes); r != 0 {
		return nil, fmt.Errorf("cuMemAlloc(out) err=%d", r)
	}
	defer e.cu.cuMemFree.Call(dOut)

	pol32 := int32(policyB)
	allOut := make([]GpuMatchOut, numSeeds*lanesPerSeed)
	for done := 0; done < numSeeds; done += batchSeeds {
		cnt := min(batchSeeds, numSeeds-done)
		chunkThreads := cnt * lanesPerSeed
		chunkSeed := baseSeed + uint64(done)*seedStride
		cnt32 := int32(cnt)
		args := [9]unsafe.Pointer{
			unsafe.Pointer(&e.dSuit),
			unsafe.Pointer(&e.dHonor),
			unsafe.Pointer(&pol32),
			unsafe.Pointer(&cfg),
			unsafe.Pointer(&chunkSeed),
			unsafe.Pointer(&seedStride),
			unsafe.Pointer(&cnt32),
			unsafe.Pointer(&mode),
			unsafe.Pointer(&dOut),
		}
		block := uint32(32)
		grid := uint32(chunkThreads)
		if r, _, _ := e.cu.cuLaunchKernel.Call(
			e.fnSim, uintptr(grid), 1, 1, uintptr(block), 1, 1, 0, 0,
			uintptr(unsafe.Pointer(&args[0])), 0,
		); r != 0 {
			return nil, fmt.Errorf("cuLaunchKernel(sim) err=%d", r)
		}
		if r, _, _ := e.cu.cuCtxSynchronize.Call(); r != 0 {
			return nil, fmt.Errorf("cuCtxSynchronize(sim) err=%d", r)
		}
		dstSlice := allOut[done*lanesPerSeed : (done+cnt)*lanesPerSeed]
		copyBytes := uintptr(chunkThreads) * unsafe.Sizeof(GpuMatchOut{})
		if r, _, _ := e.cu.cuMemcpyDtoH.Call(uintptr(unsafe.Pointer(&dstSlice[0])), dOut, copyBytes); r != 0 {
			return nil, fmt.Errorf("cuMemcpyDtoH(out) err=%d", r)
		}
	}
	return allOut, nil
}
