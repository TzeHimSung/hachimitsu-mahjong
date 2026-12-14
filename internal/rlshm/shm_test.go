package rlshm

import (
	"fmt"
	"os"
	"testing"
)

func TestCreateWriteRead(t *testing.T) {
	name := fmt.Sprintf("Local\\hachimitsu_rlshm_test_%d", os.Getpid())
	reg, err := Create(name, 4096)
	if err != nil {
		t.Fatalf("Create failed: %v", err)
	}
	defer reg.Close()

	f := reg.Float32(0, 16)
	f[0] = 3.25
	f[15] = -7.5

	i := reg.Int32(64, 8)
	i[0] = 42
	i[7] = -99

	b := reg.Uint8(128, 4)
	b[0], b[3] = 1, 255

	if reg.Float32(0, 16)[0] != 3.25 || reg.Float32(0, 16)[15] != -7.5 {
		t.Fatalf("float32 mismatch")
	}
	if reg.Int32(64, 8)[0] != 42 || reg.Int32(64, 8)[7] != -99 {
		t.Fatalf("int32 mismatch")
	}
	if reg.Uint8(128, 4)[0] != 1 || reg.Uint8(128, 4)[3] != 255 {
		t.Fatalf("uint8 mismatch")
	}
}
