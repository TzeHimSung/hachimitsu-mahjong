//go:build windows

// Package rlinfer provides a zero-CGO, thread-safe in-process ONNX Runtime
// inference engine for Hangzhou Mahjong RL policies on Windows (amd64).
// It dynamically loads onnxruntime.dll via syscall.LazyDLL, matching the
// zero-CGO pattern used by internal/mathai/gpubench/cuda_windows.go.
package rlinfer

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"unsafe"

	"github.com/TzeHimSung/hachimitsu-mahjong/internal/mathai"
	"github.com/TzeHimSung/hachimitsu-mahjong/internal/rlfeat"
)

const (
	ortAPIVersion = 17

	ortLogWarning = 2
	ortLogError   = 3

	ortEnableAll = 99

	ortArenaAllocator = 1
	ortMemTypeDefault = 0

	onnxTypeFloat = 1
	onnxTypeInt32 = 6

	// Verified 0-based function pointer slots in official ONNX Runtime struct OrtApi (v1.20+ append-only ABI).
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
	ortTableMinEntries             = 276
)

type ortAPI struct {
	dll       *syscall.LazyDLL
	dllPath   string
	version   string
	fnTable   []uintptr
	providers []string
}

var (
	ortOnce    sync.Once
	sharedORT  *ortAPI
	sharedErr  error
	envOnce    sync.Once
	sharedEnv  uintptr
	sharedMem  uintptr
	sharedEnvE error
)

func findORTDLL() (string, error) {
	candidates := []string{}
	for _, envKey := range []string{"HACHIMITSU_ORT_LIB", "HACHIMITSU_ORT_DLL"} {
		if p := strings.TrimSpace(os.Getenv(envKey)); p != "" {
			candidates = append(candidates, p)
		}
	}
	if exe, err := os.Executable(); err == nil {
		candidates = append(candidates, filepath.Join(filepath.Dir(exe), "onnxruntime.dll"))
	}
	candidates = append(candidates,
		filepath.Join("bin", "onnxruntime.dll"),
		filepath.Join(".conda", "Lib", "site-packages", "onnxruntime", "capi", "onnxruntime.dll"),
	)
	if condaPrefix := strings.TrimSpace(os.Getenv("CONDA_PREFIX")); condaPrefix != "" {
		candidates = append(candidates, filepath.Join(condaPrefix, "Lib", "site-packages", "onnxruntime", "capi", "onnxruntime.dll"))
	}
	if home, err := os.UserHomeDir(); err == nil {
		for _, base := range []string{"miniconda3", "anaconda3"} {
			glob := filepath.Join(home, base, "envs", "*", "Lib", "site-packages", "onnxruntime", "capi", "onnxruntime.dll")
			if matches, err := filepath.Glob(glob); err == nil {
				candidates = append(candidates, matches...)
			}
			candidates = append(candidates, filepath.Join(home, base, "Lib", "site-packages", "onnxruntime", "capi", "onnxruntime.dll"))
		}
	}
	candidates = append(candidates, "onnxruntime.dll")
	for _, c := range candidates {
		if c == "onnxruntime.dll" {
			return c, nil
		}
		if st, err := os.Stat(c); err == nil && !st.IsDir() {
			return c, nil
		}
	}
	return "", fmt.Errorf("rlinfer: onnxruntime.dll not found; set HACHIMITSU_ORT_DLL or place onnxruntime.dll in bin/")
}

func loadORT() (*ortAPI, error) {
	ortOnce.Do(func() {
		dllPath, err := findORTDLL()
		if err != nil {
			sharedErr = err
			return
		}
		if filepath.IsAbs(dllPath) {
			k32 := syscall.NewLazyDLL("kernel32.dll")
			setDir := k32.NewProc("SetDllDirectoryW")
			dirPtr, _ := syscall.UTF16PtrFromString(filepath.Dir(dllPath))
			_, _, _ = setDir.Call(uintptr(unsafe.Pointer(dirPtr)))
		}
		dll := syscall.NewLazyDLL(dllPath)
		if err := dll.Load(); err != nil {
			sharedErr = fmt.Errorf("rlinfer: load %s: %w", dllPath, err)
			return
		}
		procGetBase := dll.NewProc("OrtGetApiBase")
		if err := procGetBase.Find(); err != nil {
			sharedErr = fmt.Errorf("rlinfer: OrtGetApiBase missing in %s: %w", dllPath, err)
			return
		}
		basePtr, _, _ := procGetBase.Call()
		if basePtr == 0 {
			sharedErr = fmt.Errorf("rlinfer: OrtGetApiBase returned NULL")
			return
		}
		baseTable := unsafe.Slice((*uintptr)(cptr(basePtr)), 2)
		getAPI := baseTable[0]
		getVer := baseTable[1]

		verPtr, _, _ := syscall.SyscallN(getVer)
		verStr := readCString(verPtr)

		apiPtr, _, _ := syscall.SyscallN(getAPI, uintptr(ortAPIVersion))
		if apiPtr == 0 {
			sharedErr = fmt.Errorf("rlinfer: OrtApi version %d unsupported by %s (dll version %s)", ortAPIVersion, dllPath, verStr)
			return
		}
		fnTable := unsafe.Slice((*uintptr)(cptr(apiPtr)), ortTableMinEntries)
		api := &ortAPI{
			dll:     dll,
			dllPath: dllPath,
			version: verStr,
			fnTable: fnTable,
		}
		var provsPtr uintptr
		var provLen int32
		st, _, _ := syscall.SyscallN(
			fnTable[idxGetAvailableProviders],
			uintptr(unsafe.Pointer(&provsPtr)),
			uintptr(unsafe.Pointer(&provLen)),
		)
		if st == 0 && provsPtr != 0 && provLen > 0 {
			ptrs := unsafe.Slice((*uintptr)(cptr(provsPtr)), int(provLen))
			for _, p := range ptrs {
				if s := readCString(p); s != "" {
					api.providers = append(api.providers, s)
				}
			}
			stRel, _, _ := syscall.SyscallN(fnTable[idxReleaseAvailableProviders], provsPtr, uintptr(provLen))
			_ = api.checkStatus(stRel, "ReleaseAvailableProviders")
		} else if st != 0 {
			_ = api.checkStatus(st, "GetAvailableProviders")
		}
		sharedORT = api
	})
	return sharedORT, sharedErr
}

func (a *ortAPI) checkStatus(status uintptr, op string) error {
	if status == 0 {
		return nil
	}
	msgPtr, _, _ := syscall.SyscallN(a.fnTable[idxGetErrorMessage], status)
	msg := readCString(msgPtr)
	_, _, _ = syscall.SyscallN(a.fnTable[idxReleaseStatus], status)
	return fmt.Errorf("rlinfer: %s: %s", op, msg)
}

func ensureSharedEnv(api *ortAPI) (uintptr, uintptr, error) {
	envOnce.Do(func() {
		logID := cstr("hachimitsu")
		var env uintptr
		st, _, _ := syscall.SyscallN(
			api.fnTable[idxCreateEnv],
			uintptr(ortLogError),
			uintptr(unsafe.Pointer(&logID[0])),
			uintptr(unsafe.Pointer(&env)),
		)
		runtime.KeepAlive(logID)
		if err := api.checkStatus(st, "CreateEnv"); err != nil {
			sharedEnvE = err
			return
		}
		var memInfo uintptr
		st, _, _ = syscall.SyscallN(
			api.fnTable[idxCreateCpuMemoryInfo],
			uintptr(ortArenaAllocator),
			uintptr(ortMemTypeDefault),
			uintptr(unsafe.Pointer(&memInfo)),
		)
		if err := api.checkStatus(st, "CreateCpuMemoryInfo"); err != nil {
			_, _, _ = syscall.SyscallN(api.fnTable[idxReleaseEnv], env)
			sharedEnvE = err
			return
		}
		sharedEnv = env
		sharedMem = memInfo
	})
	return sharedEnv, sharedMem, sharedEnvE
}

func (a *ortAPI) hasProvider(name string) bool {
	return slices.Contains(a.providers, name)
}

func makeCStringArrays(kv [][2]string) ([][]byte, []uintptr, [][]byte, []uintptr) {
	kBufs := make([][]byte, len(kv))
	kPtrs := make([]uintptr, len(kv))
	vBufs := make([][]byte, len(kv))
	vPtrs := make([]uintptr, len(kv))
	for i, pair := range kv {
		kBufs[i] = cstr(pair[0])
		kPtrs[i] = uintptr(unsafe.Pointer(&kBufs[i][0]))
		vBufs[i] = cstr(pair[1])
		vPtrs[i] = uintptr(unsafe.Pointer(&vBufs[i][0]))
	}
	return kBufs, kPtrs, vBufs, vPtrs
}

func configureExecutionProvider(api *ortAPI, sessOpts uintptr, opts Options, intra int) (string, error) {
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
		kBufs, kPtrs, vBufs, vPtrs := makeCStringArrays(kv)
		var st uintptr
		if api.fnTable[idxAppendEPOpenVINO2] != 0 {
			st, _, _ = syscall.SyscallN(
				api.fnTable[idxAppendEPOpenVINO2],
				sessOpts,
				uintptr(unsafe.Pointer(&kPtrs[0])),
				uintptr(unsafe.Pointer(&vPtrs[0])),
				uintptr(len(kv)),
			)
		} else {
			epName := cstr("OpenVINO")
			st, _, _ = syscall.SyscallN(
				api.fnTable[idxAppendEPGeneric],
				sessOpts,
				uintptr(unsafe.Pointer(&epName[0])),
				uintptr(unsafe.Pointer(&kPtrs[0])),
				uintptr(unsafe.Pointer(&vPtrs[0])),
				uintptr(len(kv)),
			)
			runtime.KeepAlive(epName)
		}
		runtime.KeepAlive(kBufs)
		runtime.KeepAlive(vBufs)
		runtime.KeepAlive(kPtrs)
		runtime.KeepAlive(vPtrs)
		if err := api.checkStatus(st, "AppendExecutionProvider_OpenVINO_V2("+devType+")"); err != nil {
			return "", err
		}
		return "OpenVINO:" + devType, nil
	}

	tryCUDA := func() (string, error) {
		if !api.hasProvider("CUDAExecutionProvider") {
			return "", fmt.Errorf("rlinfer: CUDAExecutionProvider not available (available: %v)", api.providers)
		}
		var cuOpts uintptr
		st, _, _ := syscall.SyscallN(api.fnTable[idxCreateCUDAOpts], uintptr(unsafe.Pointer(&cuOpts)))
		if err := api.checkStatus(st, "CreateCUDAProviderOptions"); err != nil {
			return "", err
		}
		defer syscall.SyscallN(api.fnTable[idxReleaseCUDAOpts], cuOpts)
		kv := [][2]string{{"device_id", strconv.Itoa(max(0, opts.DeviceID))}}
		kBufs, kPtrs, vBufs, vPtrs := makeCStringArrays(kv)
		st, _, _ = syscall.SyscallN(
			api.fnTable[idxUpdateCUDAOpts],
			cuOpts,
			uintptr(unsafe.Pointer(&kPtrs[0])),
			uintptr(unsafe.Pointer(&vPtrs[0])),
			uintptr(len(kv)),
		)
		runtime.KeepAlive(kBufs)
		runtime.KeepAlive(vBufs)
		runtime.KeepAlive(kPtrs)
		runtime.KeepAlive(vPtrs)
		if err := api.checkStatus(st, "UpdateCUDAProviderOptions"); err != nil {
			return "", err
		}
		st, _, _ = syscall.SyscallN(api.fnTable[idxAppendEPCUDA2], sessOpts, cuOpts)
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
// Multiple goroutines (e.g. 10 parallel tables in a live room) may call
// Decide / EvalRaw concurrently with zero external locking.
type Engine struct {
	api          *ortAPI
	session      uintptr
	memInfo      uintptr
	modelPath    string
	modelID      string
	provider     string
	schemaVer    int
	tileChannels int
	globalDim    int
	pool         sync.Pool

	// Pre-allocated C string input/output names (immutable for engine lifetime).
	inNameTile []byte
	inNameSeq  []byte
	inNameGlob []byte
	inNameMask []byte
	outNameLog []byte
	inNames    [4]uintptr
	outNames   [1]uintptr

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

// NewEngine loads modelPath into a thread-safe ONNX Runtime CPU session and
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

	var sessOpts uintptr
	st, _, _ := syscall.SyscallN(api.fnTable[idxCreateSessionOptions], uintptr(unsafe.Pointer(&sessOpts)))
	if err := api.checkStatus(st, "CreateSessionOptions"); err != nil {
		return nil, err
	}
	defer syscall.SyscallN(api.fnTable[idxReleaseSessionOptions], sessOpts)

	intra := opts.IntraOpThreads
	if intra <= 0 {
		intra = 1
	}
	inter := opts.InterOpThreads
	if inter <= 0 {
		inter = 1
	}
	st, _, _ = syscall.SyscallN(api.fnTable[idxSetIntraOpNumThreads], sessOpts, uintptr(intra))
	if err := api.checkStatus(st, "SetIntraOpNumThreads"); err != nil {
		return nil, err
	}
	st, _, _ = syscall.SyscallN(api.fnTable[idxSetInterOpNumThreads], sessOpts, uintptr(inter))
	if err := api.checkStatus(st, "SetInterOpNumThreads"); err != nil {
		return nil, err
	}
	st, _, _ = syscall.SyscallN(api.fnTable[idxSetGraphOptLevel], sessOpts, uintptr(ortEnableAll))
	if err := api.checkStatus(st, "SetSessionGraphOptimizationLevel"); err != nil {
		return nil, err
	}

	providerName, err := configureExecutionProvider(api, sessOpts, opts, intra)
	if err != nil {
		return nil, err
	}

	pathUTF16, err := syscall.UTF16PtrFromString(absPath)
	if err != nil {
		return nil, err
	}
	var session uintptr
	st, _, _ = syscall.SyscallN(
		api.fnTable[idxCreateSession],
		env,
		uintptr(unsafe.Pointer(pathUTF16)),
		sessOpts,
		uintptr(unsafe.Pointer(&session)),
	)
	runtime.KeepAlive(pathUTF16)
	if err := api.checkStatus(st, "CreateSession"); err != nil {
		if resolveProvider(opts) == "auto" && providerName != "CPU" {
			var cpuOpts uintptr
			if st2, _, _ := syscall.SyscallN(api.fnTable[idxCreateSessionOptions], uintptr(unsafe.Pointer(&cpuOpts))); st2 == 0 {
				defer syscall.SyscallN(api.fnTable[idxReleaseSessionOptions], cpuOpts)
				_, _, _ = syscall.SyscallN(api.fnTable[idxSetIntraOpNumThreads], cpuOpts, uintptr(intra))
				_, _, _ = syscall.SyscallN(api.fnTable[idxSetInterOpNumThreads], cpuOpts, uintptr(inter))
				_, _, _ = syscall.SyscallN(api.fnTable[idxSetGraphOptLevel], cpuOpts, uintptr(ortEnableAll))
				st3, _, _ := syscall.SyscallN(api.fnTable[idxCreateSession], env, uintptr(unsafe.Pointer(pathUTF16)), cpuOpts, uintptr(unsafe.Pointer(&session)))
				runtime.KeepAlive(pathUTF16)
				if st3 == 0 {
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

	eng := &Engine{
		api:        api,
		session:    session,
		memInfo:    memInfo,
		modelPath:  absPath,
		provider:   providerName,
		inNameTile: cstr("tile"),
		inNameSeq:  cstr("seq"),
		inNameGlob: cstr("glob"),
		inNameMask: cstr("mask"),
		outNameLog: cstr("logits"),
	}
	eng.inNames = [4]uintptr{
		uintptr(unsafe.Pointer(&eng.inNameTile[0])),
		uintptr(unsafe.Pointer(&eng.inNameSeq[0])),
		uintptr(unsafe.Pointer(&eng.inNameGlob[0])),
		uintptr(unsafe.Pointer(&eng.inNameMask[0])),
	}
	eng.outNames = [1]uintptr{uintptr(unsafe.Pointer(&eng.outNameLog[0]))}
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

	// Validate embedded schema_version metadata to prevent train/serve skew.
	if err := eng.readAndVerifyMetadata(opts.SkipSchemaCheck); err != nil {
		eng.Close()
		return nil, err
	}

	// Warm up suit LUT once so live decisions never pay lazy cache build cost.
	var dummy mathai.Counts
	_ = mathai.EvaluateHand13(&dummy, 0)
	return eng, nil
}

func (e *Engine) readAndVerifyMetadata(skipCheck bool) error {
	var meta uintptr
	st, _, _ := syscall.SyscallN(e.api.fnTable[idxSessionGetModelMetadata], e.session, uintptr(unsafe.Pointer(&meta)))
	if err := e.api.checkStatus(st, "SessionGetModelMetadata"); err != nil {
		return err
	}
	defer syscall.SyscallN(e.api.fnTable[idxReleaseModelMetadata], meta)

	var alloc uintptr
	st, _, _ = syscall.SyscallN(e.api.fnTable[idxGetAllocatorWithDefaultOpts], uintptr(unsafe.Pointer(&alloc)))
	if err := e.api.checkStatus(st, "GetAllocatorWithDefaultOptions"); err != nil {
		return err
	}

	lookup := func(key string) (string, bool, error) {
		k := cstr(key)
		var valPtr uintptr
		st, _, _ := syscall.SyscallN(
			e.api.fnTable[idxLookupCustomMetadataMap],
			meta,
			alloc,
			uintptr(unsafe.Pointer(&k[0])),
			uintptr(unsafe.Pointer(&valPtr)),
		)
		runtime.KeepAlive(k)
		if err := e.api.checkStatus(st, "ModelMetadataLookupCustomMetadataMap"); err != nil {
			return "", false, err
		}
		if valPtr == 0 {
			return "", false, nil
		}
		s := readCString(valPtr)
		_, _, _ = syscall.SyscallN(e.api.fnTable[idxAllocatorFree], alloc, valPtr)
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

// Close releases the ONNX Runtime session. Safe to call multiple times.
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
	if e.session != 0 {
		_, _, _ = syscall.SyscallN(e.api.fnTable[idxReleaseSession], e.session)
		e.session = 0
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
	if e.closed || e.session == 0 {
		return fmt.Errorf("rlinfer: engine closed")
	}

	b64 := int64(batch)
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
	// If caller passed full-schema-v3 packed batch buffers to a v1/v2 model with B>1,
	// repack each sample's prefix cleanly so samples never misalign.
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

	tileShape := [3]int64{b64, int64(tc), rlfeat.NumTiles}
	seqShape := [3]int64{b64, rlfeat.SeqSeats, rlfeat.SeqLen}
	globShape := [2]int64{b64, int64(gd)}
	maskShape := [2]int64{b64, rlfeat.NumActions}

	var tVal, sVal, gVal, mVal uintptr
	var st uintptr

	st, _, _ = syscall.SyscallN(
		e.api.fnTable[idxCreateTensorWithData],
		e.memInfo,
		uintptr(unsafe.Pointer(&tile[0])),
		uintptr(batch*tileFeatSize*4),
		uintptr(unsafe.Pointer(&tileShape[0])),
		3,
		onnxTypeFloat,
		uintptr(unsafe.Pointer(&tVal)),
	)
	if err := e.api.checkStatus(st, "CreateTensor(tile)"); err != nil {
		return err
	}
	defer syscall.SyscallN(e.api.fnTable[idxReleaseValue], tVal)

	st, _, _ = syscall.SyscallN(
		e.api.fnTable[idxCreateTensorWithData],
		e.memInfo,
		uintptr(unsafe.Pointer(&seq[0])),
		uintptr(batch*rlfeat.SeqFeatSize*4),
		uintptr(unsafe.Pointer(&seqShape[0])),
		3,
		onnxTypeInt32,
		uintptr(unsafe.Pointer(&sVal)),
	)
	if err := e.api.checkStatus(st, "CreateTensor(seq)"); err != nil {
		return err
	}
	defer syscall.SyscallN(e.api.fnTable[idxReleaseValue], sVal)

	st, _, _ = syscall.SyscallN(
		e.api.fnTable[idxCreateTensorWithData],
		e.memInfo,
		uintptr(unsafe.Pointer(&glob[0])),
		uintptr(batch*gd*4),
		uintptr(unsafe.Pointer(&globShape[0])),
		2,
		onnxTypeFloat,
		uintptr(unsafe.Pointer(&gVal)),
	)
	if err := e.api.checkStatus(st, "CreateTensor(glob)"); err != nil {
		return err
	}
	defer syscall.SyscallN(e.api.fnTable[idxReleaseValue], gVal)

	st, _, _ = syscall.SyscallN(
		e.api.fnTable[idxCreateTensorWithData],
		e.memInfo,
		uintptr(unsafe.Pointer(&maskF[0])),
		uintptr(batch*rlfeat.NumActions*4),
		uintptr(unsafe.Pointer(&maskShape[0])),
		2,
		onnxTypeFloat,
		uintptr(unsafe.Pointer(&mVal)),
	)
	if err := e.api.checkStatus(st, "CreateTensor(mask)"); err != nil {
		return err
	}
	defer syscall.SyscallN(e.api.fnTable[idxReleaseValue], mVal)

	inputs := [4]uintptr{tVal, sVal, gVal, mVal}
	var outVal uintptr
	st, _, _ = syscall.SyscallN(
		e.api.fnTable[idxRun],
		e.session,
		0, // default OrtRunOptions
		uintptr(unsafe.Pointer(&e.inNames[0])),
		uintptr(unsafe.Pointer(&inputs[0])),
		4,
		uintptr(unsafe.Pointer(&e.outNames[0])),
		1,
		uintptr(unsafe.Pointer(&outVal)),
	)
	runtime.KeepAlive(tile)
	runtime.KeepAlive(seq)
	runtime.KeepAlive(glob)
	runtime.KeepAlive(maskF)
	runtime.KeepAlive(tileShape)
	runtime.KeepAlive(seqShape)
	runtime.KeepAlive(globShape)
	runtime.KeepAlive(maskShape)
	runtime.KeepAlive(inputs)
	if err := e.api.checkStatus(st, "Run"); err != nil {
		return err
	}
	defer syscall.SyscallN(e.api.fnTable[idxReleaseValue], outVal)

	var rawOut uintptr
	st, _, _ = syscall.SyscallN(e.api.fnTable[idxGetTensorMutableData], outVal, uintptr(unsafe.Pointer(&rawOut)))
	if err := e.api.checkStatus(st, "GetTensorMutableData"); err != nil {
		return err
	}
	outSlice := unsafe.Slice((*float32)(cptr(rawOut)), batch*rlfeat.NumActions)
	copy(dstLogits[:batch*rlfeat.NumActions], outSlice)
	return nil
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

func cstr(s string) []byte {
	b := make([]byte, len(s)+1)
	copy(b, s)
	return b
}

func cptr(p uintptr) unsafe.Pointer {
	return *(*unsafe.Pointer)(unsafe.Pointer(&p))
}

func readCString(ptr uintptr) string {
	if ptr == 0 {
		return ""
	}
	base := cptr(ptr)
	var buf []byte
	for i := 0; i < 4096; i++ {
		c := *(*byte)(unsafe.Add(base, i))
		if c == 0 {
			break
		}
		buf = append(buf, c)
	}
	return string(buf)
}
