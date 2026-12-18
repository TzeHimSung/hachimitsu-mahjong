//go:build !windows && !linux && !darwin

package rlshm

import "errors"

type Region struct{}

func Create(name string, size int) (*Region, error) {
	return nil, errors.New("rlshm: shared memory bridge is only implemented on windows, linux, and darwin")
}

func (r *Region) Name() string               { return "" }
func (r *Region) Size() int                  { return 0 }
func (r *Region) Bytes() []byte              { return nil }
func (r *Region) Float32(byteOff, n int) []float32 { return nil }
func (r *Region) Int32(byteOff, n int) []int32     { return nil }
func (r *Region) Uint8(byteOff, n int) []uint8     { return nil }
func (r *Region) Close() error               { return nil }
