// Package version defines the release version of Hachimitsu Mahjong.
package version

// Version is the semantic version of the current build.
var Version = "0.1.0"

// ClientName returns the User-Agent and X-Majiang-Client identifier.
func ClientName() string {
	return "hachimitsu-go/" + Version
}
