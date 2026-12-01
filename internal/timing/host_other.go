//go:build !windows

package timing

import (
	"os"
	"strings"
)

func hostTag() string {
	b, err := os.ReadFile("/etc/machine-id")
	if err != nil {
		return ""
	}
	return tag("host", strings.TrimSpace(string(b)))
}
