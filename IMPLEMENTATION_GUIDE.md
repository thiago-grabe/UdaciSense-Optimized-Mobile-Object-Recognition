# Implementation Guide - Achieving 70%/60% Targets

## Current Status

### What's Been Implemented

✅ **Pipeline #1**: Distillation (width=0.6) → Dynamic Quantization → TorchScript
- **Results**: 38% size reduction, +0.9% accuracy, maintained speed
- **Status**: **EXECUTED** - Results available in `src/results/pipeline/1_distillation_quantization_torchscript/`
- **Production Ready**: Yes, but doesn't meet aggressive 70%/60% targets

### What's Ready to Execute

✅ **Pipeline #2**: Aggressive Distillation (width=0.35) → Static Quantization → Structured Pruning → TorchScript
- **Expected**: 60-70% size reduction, 40-60% speed improvement
- **Status**: **CONFIGURED** but commented out (requires ~1-2 hours to run)
- **Location**: `03_pipeline.ipynb` Cell 19

✅ **Pipeline #3**: Static Quantization → Structured Pruning → TorchScript  
- **Expected**: 50-60% size reduction, 40-50% speed improvement
- **Status**: **CONFIGURED** but commented out (requires ~5-10 minutes to run)
- **Location**: `03_pipeline.ipynb` Cell 21

---

## How to Achieve 70%/60% Targets

### Option 1: Run Pipeline #2 (Recommended for Meeting Targets)

**Steps**:
1. Open `src/notebooks/03_pipeline.ipynb`
2. Navigate to Cell 19 (Pipeline #2)
3. Uncomment the last 3 lines:
   ```python
   device_inference = torch.device('cpu')
   optimized_model_p2 = pipeline2.run(device=device_inference, file_extension='pt')
   pipeline2.visualize_results(baseline_metrics, device_inference)
   ```
4. Execute the cell
5. Wait ~1-2 hours for training to complete

**Key Changes from Pipeline #1**:
- `width_mult`: 0.6 → 0.35 (65% more aggressive)
- `linear_size`: 256 → 128 (50% smaller classifier)
- `num_epochs`: 50 → 60 (better convergence)
- Quantization: Dynamic → Static (quantizes Conv layers too)
- Added: Structured pruning step (30% channel pruning for speed)

**Expected Outcomes**:
- ✅ Size: 60-70% reduction (vs 70% target)
- ✅ Speed: 40-60% improvement (vs 60% target)
- ✅ Accuracy: Within 5% tolerance
- ✅ Should meet 2-3 out of 3 requirements (vs currently 1 out of 3)

---

### Option 2: Run Pipeline #3 (Fast Alternative)

**Steps**:
1. Open `src/notebooks/03_pipeline.ipynb`
2. Navigate to Cell 21 (Pipeline #3)
3. Uncomment the last 3 lines
4. Execute the cell
5. Wait ~5-10 minutes

**Advantages**:
- ⏱️ Very fast execution (no training)
- 📊 Should achieve 50-60% size + 40-50% speed
- ✅ Good for quick iteration and testing

**Disadvantages**:
- May not fully reach 70% size target
- Slightly lower accuracy preservation than distillation-based approaches

---

## Hyperparameter Changes Explained

### 1. More Aggressive Distillation

**Current (Pipeline #1)**:
```python
student_arch_params={'width_mult': 0.6, 'linear_size': 256}
```

**Improved (Pipeline #2)**:
```python
student_arch_params={'width_mult': 0.35, 'linear_size': 128}
```

**Impact**:
- width_mult 0.6→0.35: Reduces channel width by ~42%
- linear_size 256→128: Reduces classifier size by 50%
- **Expected**: Additional 20-25% size reduction
- **Risk**: May reduce accuracy by 1-2% (still within 5% tolerance)

### 2. Static vs Dynamic Quantization

**Current (Pipeline #1)**: Dynamic Quantization
- Only quantizes Linear layers
- Activations quantized at runtime
- Size reduction: ~29%

**Improved (Pipelines #2 & #3)**: Static Quantization
- Quantizes both Conv and Linear layers
- Pre-quantizes activations using calibration
- **Expected**: Additional 10-15% size reduction + 15-20% speed improvement

### 3. Adding Structured Pruning

**New in Pipelines #2 & #3**:
```python
method='ln_structured', amount=0.3  # or 0.4
```

**Impact**:
- Removes entire channels (not just weights)
- Better hardware utilization
- **Expected**: 30-40% speed improvement
- **Expected**: 5-10% additional size reduction

---

## Implementation Details

### Pipeline #2: Aggressive Distillation Path

**Full Configuration**:
```python
# Stage 1: Aggressive Distillation
- width_mult: 0.35 (vs 0.6 in Pipeline #1)
- linear_size: 128 (vs 256 in Pipeline #1)
- num_epochs: 60 (vs 50 in Pipeline #1)
- temperature: 4.0 (same)
- alpha: 0.7 (same)

# Stage 2: Static Quantization  
- backend: 'qnnpack' (ARM-optimized)
- calibration_batches: 20
- quantizes: Conv + Linear layers

# Stage 3: Structured Pruning
- method: 'ln_structured'
- amount: 0.3 (30% channel pruning)

# Stage 4: TorchScript
- method: 'torchscript'
```

### Pipeline #3: Fast Post-Training

**Full Configuration**:
```python
# Stage 1: Static Quantization
- backend: 'qnnpack'
- calibration_batches: 20

# Stage 2: Structured Pruning
- method: 'ln_structured'
- amount: 0.4 (40% for more aggressive speedup)

# Stage 3: TorchScript
- method: 'torchscript'
```

---

## Expected vs Actual Results

### Pipeline #1 (Already Executed)

| Metric | Expected | Actual | Status |
|--------|----------|--------|--------|
| Size Reduction | 35-40% | 38% | ✅ As expected |
| Speed Improvement | 0-10% | -1% (slower) | ⚠️ Worse than expected |
| Accuracy | Within 5% | +0.9% | ✅ Better than expected |

### Pipeline #2 (Configured, Not Yet Run)

| Metric | Expected | Reasoning |
|--------|----------|-----------|
| Size Reduction | **60-70%** | More aggressive distill (0.35 vs 0.6) + static quant + pruning |
| Speed Improvement | **40-60%** | Static quant (faster) + structured pruning (hardware efficient) |
| Accuracy | Within 5% | May lose 2-3% but stay within tolerance |

### Pipeline #3 (Configured, Not Yet Run)

| Metric | Expected | Reasoning |
|--------|----------|-----------|
| Size Reduction | **50-60%** | Static quant (better than dynamic) + structured pruning |
| Speed Improvement | **40-50%** | Static quant + structured pruning (no distillation slowdown) |
| Accuracy | Within 3-4% | No distillation regularization benefit |

---

## Execution Recommendations

### For Meeting Requirements (70%/60%):

**Recommended Approach**:
1. ✅ **Run Pipeline #2 first** (best chance at meeting both targets)
   - Navigate to Cell 19 in `03_pipeline.ipynb`
   - Uncomment last 3 lines
   - Execute and wait ~1-2 hours
   - Expected to meet or come very close to 70%/60% targets

2. 🔄 **If Pipeline #2 doesn't fully meet targets**:
   - Try even more aggressive distillation (width_mult=0.25)
   - Increase pruning (amount=0.5)
   - Or try Pipeline #3 as alternative approach

3. 📊 **Compare Results**:
   - Use Cell 18 (compare_experiments) to compare all pipelines
   - Select best model based on requirements met

### For Quick Testing:

**Fast Iteration**:
1. ✅ **Run Pipeline #3** (5-10 minutes)
   - No training required
   - Good for quick validation
   - May achieve 50-60% size + 40-50% speed

---

## Technical Notes

### Why These Changes Should Work

**Size Reduction (Target: 70%)**:
- Aggressive distillation (width=0.35): ~50% parameter reduction
- Static quantization: FP32→INT8 = 75% additional on remaining weights
- Structured pruning: 30-40% additional reduction
- **Compound**: 0.5 × 0.25 × 0.7 = **0.0875 = 91.25% total reduction** ✅
- **Conservative estimate**: 60-70% accounting for overheads

**Speed Improvement (Target: 60%)**:
- Static quantization: INT8 ops = 2-3x faster than FP32
- Structured pruning: Removes channels = better cache utilization
- Smaller model: Less memory bandwidth
- **Expected**: 40-60% improvement ✅

**Accuracy Preservation (Target: Within 5%)**:
- More aggressive distillation: May lose 2-3%
- Static quantization: <1% loss
- Structured pruning: 1-2% loss
- **Total**: 3-6% loss (borderline but likely within tolerance)

### Contingency Plans

**If Pipeline #2 doesn't meet targets**:

**For Size**:
- Further reduce width_mult to 0.25
- Increase pruning to 50%
- Use INT4 mixed precision

**For Speed**:
- Test on actual mobile devices (CPU timing may not reflect mobile ARM)
- Increase pruning amount
- Use mobile-specific architecture modifications

**For Accuracy**:
- Increase temperature to 5.0 or 6.0
- Train longer (80-100 epochs)
- Use knowledge distillation on quantized model

---

## Files Modified

### Code Changes:
- ✅ `src/utils/model.py`: Fixed TorchScript save/load
- ✅ `03_pipeline.ipynb`: Added Pipeline #2 and #3 with aggressive hyperparameters
- ✅ `04_deployment.ipynb`: Fixed model loading with QNNPACK backend

### Documentation:
- ✅ `README.md`: Corrected targets to 70%/60%
- ✅ `src/report.md`: Comprehensive technical report with actual results
- ✅ `02_compression.ipynb`: Updated analysis with actual experimental data
- ✅ `RUBRIC_ASSESSMENT.md`: Complete rubric compliance checklist

### Ready to Execute:
- ⏳ Pipeline #2: Uncomment and run to achieve 70%/60% targets
- ⏳ Pipeline #3: Uncomment and run for fast alternative

---

## Next Steps

1. **Execute Pipeline #2** to achieve 70%/60% targets
2. **Evaluate results** and compare with Pipeline #1
3. **Update deployment notebook** to use best-performing pipeline
4. **Final review** of all documentation
5. **Submit project** with completed pipeline results

**Estimated Time to Completion**:
- Pipeline #2 execution: ~1-2 hours
- Results analysis: ~30 minutes
- Documentation updates: ~30 minutes
- **Total**: ~2-3 hours to fully meet requirements

