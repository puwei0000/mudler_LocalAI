// SPDX-License-Identifier: MIT
package hostops

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/mudler/LocalAI/core/schema"
	"github.com/mudler/LocalAI/pkg/addons/contract"
)

type fakeExporter struct {
	owner map[string]string
	path  string
	calls int
	user  string
	req   schema.ExportRequest
	err   error
}

func (f *fakeExporter) ExportModel(_ context.Context, user, jobID string, req schema.ExportRequest) (string, error) {
	f.calls++
	f.user = user
	f.req = req
	if o, ok := f.owner[jobID]; !ok || (user != "" && o != user) {
		return "", fmt.Errorf("%w: job not found", ErrNotFound)
	}
	if f.err != nil {
		return "", f.err
	}
	return f.path, nil
}

type fakeImporter struct {
	path  string
	calls int
	err   error
}

func (f *fakeImporter) ImportModel(_ context.Context, _ string, _ string, _ schema.QuantizationImportRequest) (string, error) {
	f.calls++
	if f.err != nil {
		return "", f.err
	}
	return f.path, nil
}

func modelSpecs(t *testing.T, ex Exporter, im Importer) map[string]Spec {
	t.Helper()
	b := New(NewInFlight(), func(string, string) bool { return true }, contract.DefaultLimits())
	if err := RegisterEngineModels(b, ex, im); err != nil {
		t.Fatal(err)
	}
	return b.specs
}

func TestExportRegistersAModelAndReturnsOnlyItsName(t *testing.T) {
	ex := &fakeExporter{owner: map[string]string{"j1": "u1"}, path: "/models/my-model"}
	s := modelSpecs(t, ex, nil)
	out, err := call(t, s["finetune.export"], "named-user", "u1", `{"jobId":"j1","name":"my-model","exportFormat":"lora"}`)
	if err != nil {
		t.Fatal(err)
	}
	if string(out) != `{"model":"my-model"}` {
		t.Fatalf("got %s", out)
	}
	if strings.Contains(string(out), "/") {
		t.Fatalf("result carries a path: %s", out)
	}
	if ex.user != "u1" || ex.req.Name != "my-model" || ex.req.ExportFormat != "lora" {
		t.Fatalf("service got user=%q req=%+v", ex.user, ex.req)
	}
}

func TestExportRefusesABadName(t *testing.T) {
	ex := &fakeExporter{owner: map[string]string{"j1": "u1"}, path: "/models/x"}
	s := modelSpecs(t, ex, nil)
	long := strings.Repeat("a", 65)
	for _, name := range []string{"../x", "a/b", "   ", long} {
		args, _ := json.Marshal(map[string]string{"jobId": "j1", "name": name})
		if _, err := call(t, s["finetune.export"], "named-user", "u1", string(args)); !errors.Is(err, ErrBadRequest) {
			t.Fatalf("%q: want ErrBadRequest, got %v", name, err)
		}
	}
	if ex.calls != 0 {
		t.Fatalf("service called %d times for a refused name", ex.calls)
	}
}

func TestExportRefusesAnExportFormatThatIsNotListed(t *testing.T) {
	ex := &fakeExporter{owner: map[string]string{"j1": "u1"}, path: "/models/x"}
	s := modelSpecs(t, ex, nil)
	for _, f := range []string{"adapter", "merged_8bit", "GGUF", "gguf "} {
		args, _ := json.Marshal(map[string]string{"jobId": "j1", "exportFormat": f})
		if _, err := call(t, s["finetune.export"], "named-user", "u1", string(args)); !errors.Is(err, ErrBadRequest) {
			t.Fatalf("%q: want ErrBadRequest, got %v", f, err)
		}
	}
	for _, f := range []string{"lora", "merged_16bit", "merged_4bit", "gguf"} {
		args, _ := json.Marshal(map[string]string{"jobId": "j1", "exportFormat": f})
		if _, err := call(t, s["finetune.export"], "named-user", "u1", string(args)); err != nil {
			t.Fatalf("%q: %v", f, err)
		}
	}
}

func TestExportOfAnotherUsersJobIsNotFound(t *testing.T) {
	ex := &fakeExporter{owner: map[string]string{"j1": "u2"}, path: "/models/x"}
	s := modelSpecs(t, ex, nil)
	if _, err := call(t, s["finetune.export"], "named-user", "u1", `{"jobId":"j1"}`); !errors.Is(err, ErrNotFound) {
		t.Fatalf("got %v", err)
	}
}

func TestExportRunsOncePerOperationID(t *testing.T) {
	ex := &fakeExporter{owner: map[string]string{"j1": "u1"}, path: "/models/my-model"}
	b := New(NewInFlight(), func(string, string) bool { return true }, contract.DefaultLimits())
	if err := RegisterEngineModels(b, ex, nil); err != nil {
		t.Fatal(err)
	}
	spec := b.specs["finetune.export"]
	c := Call{AddonID: "fine-tuning", OperationID: "op1", Actor: contract.Actor{UserID: "u1", Mode: "named-user"}, Arguments: json.RawMessage(`{"jobId":"j1"}`)}
	first, err := b.run(context.Background(), spec, c)
	if err != nil {
		t.Fatal(err)
	}
	second, err := b.run(context.Background(), spec, c)
	if err != nil {
		t.Fatal(err)
	}
	if ex.calls != 1 || string(first) != string(second) {
		t.Fatalf("calls=%d first=%s second=%s", ex.calls, first, second)
	}
}

func TestExportRefusesAReturnedPathThatIsNotAModelName(t *testing.T) {
	ex := &fakeExporter{owner: map[string]string{"j1": "u1"}, path: "/models/bad name"}
	s := modelSpecs(t, ex, nil)
	if _, err := call(t, s["finetune.export"], "named-user", "u1", `{"jobId":"j1"}`); err == nil || errors.Is(err, ErrBadRequest) {
		t.Fatalf("want an outage error, got %v", err)
	}
}

func TestImportRegistersTheQuantizedModelAndReturnsOnlyItsName(t *testing.T) {
	im := &fakeImporter{path: "/models/q-model"}
	s := modelSpecs(t, nil, im)
	out, err := call(t, s["quantize.import"], "named-user", "u1", `{"jobId":"q1","name":"q-model"}`)
	if err != nil {
		t.Fatal(err)
	}
	if string(out) != `{"model":"q-model"}` {
		t.Fatalf("got %s", out)
	}
}

func TestImportOfAJobThatIsNotCompletedIsAConflict(t *testing.T) {
	im := &fakeImporter{err: fmt.Errorf("%w: job q1 is not completed", ErrConflict)}
	s := modelSpecs(t, nil, im)
	if _, err := call(t, s["quantize.import"], "named-user", "u1", `{"jobId":"q1"}`); !errors.Is(err, ErrConflict) {
		t.Fatalf("got %v", err)
	}
}

func TestModelOperationsAreApplyAndIdempotent(t *testing.T) {
	s := modelSpecs(t, &fakeExporter{}, &fakeImporter{})
	for _, op := range []string{"finetune.export", "quantize.import"} {
		if s[op].Scope != "apply" || !s[op].Idempotent {
			t.Fatalf("%s: scope=%q idempotent=%v", op, s[op].Scope, s[op].Idempotent)
		}
	}
	if s["finetune.export"].Feature != featureFineTuning || s["quantize.import"].Feature != featureQuantization {
		t.Fatalf("features: %q %q", s["finetune.export"].Feature, s["quantize.import"].Feature)
	}
}
