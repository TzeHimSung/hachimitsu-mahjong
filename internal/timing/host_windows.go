//go:build windows

package timing

import (
	"syscall"
	"unsafe"
)

// Hash the OS machine identifier locally; never persist the underlying value.
func hostTag() string {
	sub, _ := syscall.UTF16PtrFromString(`SOFTWARE\Microsoft\Cryptography`)
	name, _ := syscall.UTF16PtrFromString("MachineGuid")
	var key syscall.Handle
	if syscall.RegOpenKeyEx(syscall.HKEY_LOCAL_MACHINE, sub, 0, syscall.KEY_READ|syscall.KEY_WOW64_64KEY, &key) != nil {
		return ""
	}
	defer syscall.RegCloseKey(key)
	var b [128]uint16
	size := uint32(len(b) * 2)
	var typ uint32
	if syscall.RegQueryValueEx(key, name, nil, &typ, (*byte)(unsafe.Pointer(&b[0])), &size) != nil || typ != syscall.REG_SZ {
		return ""
	}
	return tag("host", syscall.UTF16ToString(b[:]))
}
