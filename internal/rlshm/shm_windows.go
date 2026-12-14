//go:build windows

// Package rlshm provides zero-copy Windows named shared memory regions for
// high-throughput data exchange between Go simulation/encoding workers and
// Python PyTorch training processes.
package rlshm

import (
	"fmt"
	"syscall"
	"unsafe"
)

const (
	pageReadWrite   = 0x04
	fileMapAllAccess = 0xF001F
)

var (
	kernel32           = syscall.NewLazyDLL("kernel32.dll")
	procCreateFileMapW = kernel32.NewProc("CreateFileMappingW")
	procMapViewOfFile  = kernel32.NewProc("MapViewOfFile")
	procUnmapView      = kernel32.NewProc("UnmapViewOfFile")
	procCloseHandle    = kernel32.NewProc("CloseHandle")
)

// Region holds a mapped named shared-memory buffer.
type Region struct {
	name   string
	size   int
	handle syscall.Handle
	addr   uintptr
	base   unsafe.Pointer
	buf    []byte
}

func cptr(p uintptr) unsafe.Pointer {
	return *(*unsafe.Pointer)(unsafe.Pointer(&p))
}

// Create allocates or opens a named pagefile-backed shared memory region of size bytes.
func Create(name string, size int) (*Region, error) {
	if size <= 0 {
		return nil, fmt.Errorf("rlshm: invalid size %d", size)
	}
	namePtr, err := syscall.UTF16PtrFromString(name)
	if err != nil {
		return nil, fmt.Errorf("rlshm: name %q: %w", name, err)
	}
	sz64 := uint64(size)
	hi := uintptr(sz64 >> 32)
	lo := uintptr(sz64 & 0xffffffff)
	inv := ^uintptr(0) // INVALID_HANDLE_VALUE

	h, _, callErr := procCreateFileMapW.Call(
		inv,
		0,
		pageReadWrite,
		hi,
		lo,
		uintptr(unsafe.Pointer(namePtr)),
	)
	if h == 0 {
		return nil, fmt.Errorf("rlshm: CreateFileMappingW(%s, %d): %w", name, size, callErr)
	}

	addr, _, mapErr := procMapViewOfFile.Call(h, fileMapAllAccess, 0, 0, uintptr(size))
	if addr == 0 {
		_, _, _ = procCloseHandle.Call(h)
		return nil, fmt.Errorf("rlshm: MapViewOfFile(%s, %d): %w", name, size, mapErr)
	}

	base := cptr(addr)
	buf := unsafe.Slice((*byte)(base), size)
	return &Region{
		name:   name,
		size:   size,
		handle: syscall.Handle(h),
		addr:   addr,
		base:   base,
		buf:    buf,
	}, nil
}

// Name returns the OS shared memory tag name.
func (r *Region) Name() string { return r.name }

// Size returns the byte length of the mapped region.
func (r *Region) Size() int { return r.size }

// Bytes returns the raw byte slice backed by shared memory.
func (r *Region) Bytes() []byte { return r.buf }

// Float32 returns a float32 view starting at byte offset byteOff with n elements.
func (r *Region) Float32(byteOff, n int) []float32 {
	if byteOff < 0 || byteOff%4 != 0 || byteOff+n*4 > r.size {
		panic(fmt.Sprintf("rlshm: Float32 slice out of bounds (off=%d n=%d size=%d)", byteOff, n, r.size))
	}
	return unsafe.Slice((*float32)(unsafe.Add(r.base, byteOff)), n)
}

// Int32 returns an int32 view starting at byte offset byteOff with n elements.
func (r *Region) Int32(byteOff, n int) []int32 {
	if byteOff < 0 || byteOff%4 != 0 || byteOff+n*4 > r.size {
		panic(fmt.Sprintf("rlshm: Int32 slice out of bounds (off=%d n=%d size=%d)", byteOff, n, r.size))
	}
	return unsafe.Slice((*int32)(unsafe.Add(r.base, byteOff)), n)
}

// Uint8 returns a uint8 view starting at byte offset byteOff with n elements.
func (r *Region) Uint8(byteOff, n int) []uint8 {
	if byteOff < 0 || byteOff+n > r.size {
		panic(fmt.Sprintf("rlshm: Uint8 slice out of bounds (off=%d n=%d size=%d)", byteOff, n, r.size))
	}
	return r.buf[byteOff : byteOff+n]
}

// Close unmaps the shared memory view and releases the OS handle.
func (r *Region) Close() error {
	if r == nil || r.addr == 0 {
		return nil
	}
	_, _, _ = procUnmapView.Call(r.addr)
	_, _, _ = procCloseHandle.Call(uintptr(r.handle))
	r.addr = 0
	r.handle = 0
	r.buf = nil
	return nil
}
