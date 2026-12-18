//go:build linux || darwin

// Package rlshm provides zero-copy shared memory regions for high-throughput
// data exchange between Go simulation/encoding workers and Python PyTorch
// training/evaluation processes.
package rlshm

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"unsafe"
)

// Region holds a mapped POSIX shared-memory buffer backed by /dev/shm (Linux)
// or os.TempDir() (fallback).
type Region struct {
	name string
	size int
	file *os.File
	base unsafe.Pointer
	buf  []byte
}

func sanitizeShmName(name string) string {
	s := strings.TrimSpace(name)
	for _, pref := range []string{`Local\`, `Global\`, `local\`, `global\`} {
		s = strings.TrimPrefix(s, pref)
	}
	s = strings.ReplaceAll(s, `\`, "_")
	s = strings.ReplaceAll(s, `/`, "_")
	s = strings.ReplaceAll(s, "..", "_")
	s = strings.TrimLeft(s, "._")
	if s == "" {
		s = fmt.Sprintf("hachimitsu_shm_%d", os.Getpid())
	}
	return s
}

func shmBaseDir() string {
	if st, err := os.Stat("/dev/shm"); err == nil && st.IsDir() {
		return "/dev/shm"
	}
	return os.TempDir()
}

// Create allocates a RAM-backed shared memory file and maps it read/write.
// Region.Name() returns the full filesystem path so Python clients can mmap it.
func Create(name string, size int) (*Region, error) {
	if size <= 0 {
		return nil, fmt.Errorf("rlshm: invalid size %d", size)
	}
	fullPath := filepath.Join(shmBaseDir(), sanitizeShmName(name))
	f, err := os.OpenFile(fullPath, os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0o600)
	if err != nil {
		return nil, fmt.Errorf("rlshm: open %s: %w", fullPath, err)
	}
	if err := f.Truncate(int64(size)); err != nil {
		_ = f.Close()
		_ = os.Remove(fullPath)
		return nil, fmt.Errorf("rlshm: truncate %s (%d bytes): %w", fullPath, size, err)
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	if err != nil {
		_ = f.Close()
		_ = os.Remove(fullPath)
		return nil, fmt.Errorf("rlshm: mmap %s (%d bytes): %w", fullPath, size, err)
	}
	return &Region{
		name: fullPath,
		size: size,
		file: f,
		base: unsafe.Pointer(&data[0]),
		buf:  data,
	}, nil
}

// Name returns the OS shared memory path (e.g. /dev/shm/<name>).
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

// Close unmaps the shared memory view, closes the descriptor, and removes the file.
func (r *Region) Close() error {
	if r == nil || r.buf == nil {
		return nil
	}
	unmapErr := syscall.Munmap(r.buf)
	r.buf = nil
	r.base = nil
	var closeErr error
	if r.file != nil {
		closeErr = r.file.Close()
		r.file = nil
	}
	if r.name != "" {
		_ = os.Remove(r.name)
	}
	if unmapErr != nil {
		return unmapErr
	}
	return closeErr
}
