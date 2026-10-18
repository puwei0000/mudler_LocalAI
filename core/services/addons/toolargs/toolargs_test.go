// SPDX-License-Identifier: MIT
package toolargs

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

// args builds an argument object of exactly n bytes with one string property.
func args(n int) json.RawMessage {
	const frame = `{"content":""}`
	return json.RawMessage(`{"content":"` + strings.Repeat("a", n-len(frame)) + `"}`)
}

func TestTheArgumentLimitIsOneMiBAndOneByteMoreIsRefused(t *testing.T) {
	if MaxArgumentBytes != 1<<20 {
		t.Fatalf("limit %d, want 1 MiB", MaxArgumentBytes)
	}
	params := map[string]any{"properties": map[string]any{"content": map[string]any{"type": "string"}}}
	if _, _, err := Bind("t", params, args(MaxArgumentBytes), false); err != nil {
		t.Fatalf("exactly 1 MiB must be accepted: %v", err)
	}
	if _, _, err := Bind("t", params, args(MaxArgumentBytes+1), false); !errors.Is(err, ErrInvalid) {
		t.Fatalf("1 MiB + 1 byte must be refused, got %v", err)
	}
}
