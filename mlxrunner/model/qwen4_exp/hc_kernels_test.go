package qwen4_exp

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestHyperConnectionKernelsMatchGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const streams, hidden = 4, 2048
		cfg := &Config{HCCount: streams, HiddenSize: hidden, RMSNormEps: 1e-6}
		bf := func(v []float32, shape ...int) *mlx.Array {
			return mlx.FromValues(v, shape...).AsType(mlx.DTypeBFloat16)
		}

		count := mlx.NewScalarArray(float32(streams))
		for _, rows := range []int{1, 8, 33} {
			normed := bf(combinePattern(rows*streams*hidden, 37, 0.03), rows, streams*hidden)
			mix := bf(combinePattern(rows*streams*hidden, 53, 0.05), rows, streams*hidden)
			want := hyperConnectionMix(normed.Reshape(1, rows, streams, hidden), mix.Reshape(1, rows, streams, hidden), count.AsType(mlx.DTypeBFloat16))
			mixed := hcMix(normed, mix, streams, hidden)
			if mixed == nil {
				t.Fatal("mix declined a supported shape")
			}
			requireBF16Identical(t, "mix", mixed, want.Reshape(rows, hidden))

			residual := bf(combinePattern(rows*streams*hidden, 29, 0.04), rows, streams*hidden)
			branch := bf(combinePattern(rows*hidden, 19, 0.02), rows, hidden)
			// Packed rows: 6 down columns, then the 4 inject logits.
			const width, offset = 10, 6
			packed := bf(combinePattern(rows*width, 7, 0.3), rows, width)
			logits := packed.Slice(mlx.Slice(), mlx.Slice(offset, width))
			wantInject := hyperConnectionInject(residual.Reshape(rows, streams, hidden), branch.Reshape(rows, hidden), logits, count.AsType(mlx.DTypeBFloat16))[0]
			got := hcInject(residual, branch, packed, streams, hidden, width, offset)
			if got == nil {
				t.Fatal("inject declined a supported shape")
			}
			requireBF16Identical(t, "inject", got, wantInject)

			weight := bf(combinePattern(streams*hidden, 13, 0.01), streams, hidden)
			norm := &streamRMSNorm{Weight: mlx.AddScalar(weight, 1), Eps: cfg.RMSNormEps}
			out, normedOut := hcInjectNorm(residual, branch, packed, streams, hidden, width, offset, norm.Weight, cfg.RMSNormEps)
			if out == nil {
				t.Fatal("inject+norm declined a supported shape")
			}
			requireBF16Identical(t, "inject+norm residual", out, wantInject)
			wantNorm := norm.Forward(wantInject, cfg.RMSNormEps)
			requireBF16Identical(t, "inject+norm normed", normedOut, wantNorm)
		}
	})
}

func TestHCMixSignedZero(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		const streams, hidden, inputs = 4, 8, 256
		w := randomMXFP8(rand.New(rand.NewPCG(17, 23)), streams*hidden, inputs)
		x := mlx.Zeros(mlx.DTypeBFloat16, 1, inputs)
		values := make([]float32, streams*hidden)
		for i := range values {
			values[i] = math.Float32frombits(1 << 31)
		}
		normed := mlx.FromValues(values, 1, streams*hidden).AsType(mlx.DTypeBFloat16)
		mix := stockMXFP8(x, w)
		count := mlx.NewScalarArray(streams).AsType(mlx.DTypeBFloat16)
		want := hyperConnectionMix(normed.Reshape(1, 1, streams, hidden), mix.Reshape(1, 1, streams, hidden), count)
		a, b := bf16Floats(t, "signed zeros", normed, mix)
		for i := range a {
			if math.Float32bits(a[i]) != 1<<31 || math.Float32bits(b[i]) != 0 {
				t.Fatalf("fixture[%d] = %v, %v, want -0, +0", i, a[i], b[i])
			}
		}
		plain := hcMix(normed, mix, streams, hidden)
		if plain == nil {
			t.Fatal("mix kernel declined signed-zero fixture")
		}
		requireBF16Identical(t, "mix signed zero", plain, want)
	})
}

// PrepareNormed's fused path matches the graph path at the model's real
// dimensions, including the packed inject logits Inject reads from the fused
// down projection's raw output. The row count past the kernels' reach exercises
// the graph path itself.
func TestHyperConnectionPrepareFusedMatchesGraph(t *testing.T) {
	mlxtest.SkipHeavy(t)
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		mlx.EnableCompile()
		defer mlx.DisableCompile()
		const streams, hidden, lowRank = 4, 2048, 256
		cfg := &Config{HCCount: streams, HiddenSize: hidden, RMSNormEps: 1e-6}
		random := rand.New(rand.NewPCG(29, 31))
		down := randomMXFP8(random, lowRank, streams*hidden)
		inject := randomMXFP8(random, streams, streams*hidden)
		up := randomMXFP8(random, streams*hidden, lowRank)
		weight := make([]float32, streams*hidden)
		for i := range weight {
			weight[i] = float32(random.NormFloat64()) * 0.1
		}
		h := &hyperConnection{
			Norm:        &streamRMSNorm{Weight: mlx.AddScalar(mlx.FromValues(weight, streams, hidden), 1), Eps: cfg.RMSNormEps},
			InputMixUp:  up.linear(),
			PackedInput: packHyperConnectionInput(down.linear(), inject.linear()),
			MixDownDim:  lowRank,
			Count:       mlx.NewScalarArray(float32(streams)).AsType(mlx.DTypeBFloat16),
		}
		if h.PackedInput == nil {
			t.Fatal("packing declined mxfp8 linears")
		}
		for _, rows := range []int{1, 4, 8, 16, 20, 24, 32} {
			values := make([]float32, rows*streams*hidden)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			residual := mlx.FromValues(values, 1, rows, streams*hidden).AsType(mlx.DTypeBFloat16)
			branch, state := h.Prepare(residual, cfg)
			injected := h.Inject(state, branch, cfg)

			// Rebuild the original BF16 graph from the input residual.
			normed := h.Norm.Forward(residual, cfg.RMSNormEps)
			packed := h.PackedInput.Forward(normed)
			silu := hyperConnectionSiLU(packed.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, lowRank)), h.Count)
			mix := h.InputMixUp.Forward(silu)
			wantBranch := hyperConnectionMix(
				normed.Reshape(1, rows, streams, hidden),
				mix.Reshape(1, rows, streams, hidden),
				h.Count)
			wantInject := hyperConnectionInject(
				residual.Reshape(1, rows, streams, hidden),
				wantBranch.Reshape(1, rows, hidden),
				packed.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(lowRank, mlx.End)).Reshape(1, rows, streams),
				h.Count)[0]
			label := fmt.Sprintf("rows %d", rows)
			requireBF16Identical(t, "prepare branch "+label, branch, wantBranch)
			requireBF16Identical(t, "inject "+label, injected, wantInject)
			stored, normalized := h.InjectNorm(state, branch, h.Norm, cfg)
			requireBF16Identical(t, "stored "+label, stored, wantInject)
			requireBF16Identical(t, "next norm "+label, normalized, h.Norm.Forward(wantInject, cfg.RMSNormEps))
		}
	})
}

// The BF16 update is exactly 1.25. Carrying it in float until the add
// leaves a small residual that the next normalization amplifies.
func TestHCInjectNormCancellation(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		mlx.EnableCompile()
		defer mlx.DisableCompile()
		const streams, hidden = 4, 2048
		const eps float32 = 1e-6
		fill := func(v float32, shape ...int) *mlx.Array {
			return mlx.Zeros(mlx.DTypeBFloat16, shape...).Add(mlx.NewScalarArray(v).AsType(mlx.DTypeBFloat16))
		}
		cfg := &Config{HCCount: streams, HiddenSize: hidden, RMSNormEps: eps}
		h := &hyperConnection{Count: mlx.NewScalarArray(float32(streams)).AsType(mlx.DTypeBFloat16)}
		norm := &streamRMSNorm{Weight: fill(1, streams, hidden), Eps: eps}
		branch := fill(1, 1, 1, hidden)
		for _, v := range []float32{-1.25, -1.2421875} {
			state := hyperConnectionState{residual: fill(v, 1, 1, streams*hidden), inject: fill(2, 1, 1, streams)}
			want := h.injectGraph(state, branch, cfg)
			wantNorm := norm.Forward(want, eps)
			out, normalized := hcInjectNorm(state.residual, branch, state.inject, streams, hidden, streams, 0, norm.Weight, eps)
			if out == nil || normalized == nil {
				t.Fatal("inject+norm declined")
			}
			requireBF16Identical(t, "residual", out, want)
			requireBF16Identical(t, "normalized", normalized, wantNorm)
			requireBF16Identical(t, "inject", h.Inject(state, branch, cfg), want)
		}
	})
}

// TestHCKernelsDecline checks each connection kernel's shape predicate: the
// layout a launch cannot read must decline rather than read garbage.
func TestHCKernelsDecline(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(59, 13))
		const streams, hidden = 4, 64
		rows := func(n, width int) *mlx.Array {
			values := make([]float32, n*width)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			return mlx.FromValues(values, n, width).AsType(mlx.DTypeBFloat16)
		}
		for _, c := range []struct {
			name     string
			declined func() bool
		}{
			{"mix size mismatch", func() bool {
				return hcMix(rows(1, streams*hidden), rows(2, streams*hidden), streams, hidden) == nil
			}},
			{"mix wrong tail", func() bool {
				return hcMix(rows(1, 16), rows(1, 16), streams, 2) == nil
			}},
			{"inject branch width", func() bool {
				return hcInject(rows(1, hidden), rows(1, 2*hidden), rows(1, 10),
					1, hidden, 10, 0) == nil
			}},
			{"inject norm width", func() bool {
				// The inject layout fits, but the norm requires a multiple of 256.
				const odd = 72
				out, _ := hcInjectNorm(rows(1, odd), rows(1, odd), rows(1, 10),
					1, odd, 10, 0, rows(1, odd), 1e-6)
				return out == nil
			}},
		} {
			if !c.declined() {
				t.Errorf("%s: kernel took a shape it must decline", c.name)
			}
		}
		// Keep all flat sizes valid, including a supported norm width.
		const width = 256
		for _, c := range []struct {
			name                       string
			rows, tail, stride, offset int
		}{
			{"short packed logits", 1, streams * width, 2, 1},
			{"past row end", 1, streams * width, 5, 2},
			{"negative offset", 1, streams * width, 5, -1},
			{"overflowing offset", 1, streams * width, 5, math.MaxInt},
			{"wrong residual tail", 2, 2 * streams * width, 5, 1},
		} {
			residual := rows(1, c.tail)
			branch := rows(c.rows, width)
			logits := rows(c.rows, c.stride)
			if hcInject(residual, branch, logits, streams, width, c.stride, c.offset) != nil {
				t.Errorf("inject accepted %s", c.name)
			}
			out, norm := hcInjectNorm(residual, branch, logits, streams, width, c.stride, c.offset, rows(streams, width), 1e-6)
			if out != nil || norm != nil {
				t.Errorf("inject+norm accepted %s", c.name)
			}
		}
	})
}
