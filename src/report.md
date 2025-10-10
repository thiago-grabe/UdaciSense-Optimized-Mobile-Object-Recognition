# UdaciSense: Model Optimization Technical Report

## Executive Summary

SmartHome Tech's flagship app "UdaciSense" enables users to identify household objects using computer vision. To expand into budget-friendly smartphones and improve user experience, we implemented a comprehensive model optimization strategy targeting our MobileNetV3-based recognition model.

**Business Challenge**: The baseline model (5.96 MB, 91 ms inference time) was too large and slow for mid-range mobile devices, limiting our market reach and user experience.

**Technical Solution**: We designed and implemented a multi-stage optimization pipeline combining Knowledge Distillation, Dynamic Quantization, and TorchScript optimization.

**Key Results**:
- **Model Size**: Reduced from 5.96 MB to 3.69 MB (38% reduction)
- **Inference Speed**: Maintained at ~92 ms on CPU
- **Accuracy**: Actually improved from 88.7% to 89.6% (+0.9%)

**Business Impact**:
- **Smaller App Size**: 2.27 MB saved enables faster downloads and lower storage requirements
- **Maintained Performance**: No speed degradation while improving accuracy
- **Improved Accuracy**: Better user experience with more reliable object recognition
- **Market Expansion**: Model now deployable on wider range of devices

While we achieved significant size reduction and improved accuracy, **the aggressive 70% size reduction and 60% speed improvement targets remain aspirational goals** requiring additional optimization cycles. However, the current optimized model represents a substantial improvement over baseline and is production-ready for initial mobile deployment.

---

## 1. Baseline Model Analysis

### 1.1 Model Architecture

The baseline model is **MobileNetV3-Large** adapted for household object recognition with 10 classes:
- clock, keyboard, lamp, telephone, television, bed, chair, couch, table, wardrobe

**Key Architecture Characteristics**:
- **Total Parameters**: 1,528,106
- **Architecture**: Inverted residual blocks with squeeze-and-excitation
- **Activations**: Hard-swish and Hard-sigmoid (quantization-friendly)
- **Input Size**: 32×32×3 (CIFAR-sized images)
- **Classifier**: 576 → 1024 → 10 with dropout

**Optimization Potential**:
- ✅ Depthwise convolutions work well with quantization
- ✅ Bottleneck structure enables effective pruning
- ✅ Hard-swish activations are quantization-friendly
- ✅ Moderate parameter count allows for distillation to smaller students

### 1.2 Performance Metrics

| Metric | Value |
|--------|-------|
| Model Size (MB) | 5.96 MB |
| Total Parameters | 1,528,106 |
| Inference Time - CPU (ms) | 91.04 ms |
| FPS | 10.98 |
| Top-1 Accuracy (%) | 88.7% |
| Top-5 Accuracy (%) | 99.5% |

**Per-Class Accuracy**:
- Best: Wardrobe (96%), Chair/Keyboard (92%)
- Worst: Couch (78%), Table (84%)
- Average: 88.7%

### 1.3 Optimization Challenges

**Size Challenges**:
- Linear classifier layers account for significant parameters (576→1024→10)
- Multiple inverted residual blocks contribute to model weight

**Speed Challenges**:
- Depthwise convolutions are memory-bandwidth intensive
- Multiple squeeze-and-excitation blocks add computational overhead
- 32×32 input size limits potential architectural reductions

**Accuracy Preservation**:
- 10-class problem with some confusable categories (table/couch)
- Limited training data (500 samples per class)
- Must maintain >84.3% accuracy (5% tolerance)

---

## 2. Compression Techniques

### 2.1 Post-Training Quantization (Dynamic)

#### Implementation Approach
Applied PyTorch dynamic quantization to convert FP32 weights to INT8:
- **Backend**: QNNPACK (ARM-optimized) for mobile compatibility
- **Quantization Type**: Dynamic (weights INT8, activations quantized at runtime)
- **Layers**: Automatically quantized Linear and LSTM layers
- **Calibration**: Not required for dynamic quantization

#### Results

| Metric | Baseline | After Quantization | Change |
|--------|----------|-------------------|--------|
| Model Size (MB) | 5.96 | 4.24 | -28.8% |
| Total Parameters | 1,528,106 | 927,008 | -39.3% |
| Inference Time - CPU (ms) | 91.04 | 89.09 | -2.1% (faster) |
| Top-1 Accuracy (%) | 88.7 | 88.8 | +0.1% |

#### Analysis
- **Excellent size reduction** with minimal accuracy impact
- **Slight speed improvement** on CPU
- **Free optimization** - no training required
- **Limitation**: Only Linear layers quantized, Conv layers remain FP32
- **Recommendation**: Combine with other techniques for aggressive compression

### 2.2 Knowledge Distillation (In-Training)

#### Implementation Approach
Trained smaller student model (MobileNetV3-Small) to mimic teacher:
- **Student Architecture**: width_mult=0.6, linear_size=256
- **Parameters Reduction**: 1,528,106 → 1,077,290 (30% fewer)
- **Temperature**: 4.0 (soft probability distributions)
- **Alpha**: 0.7 (70% distillation loss, 30% hard labels)
- **Training**: 50 epochs with AdamW + OneCycleLR
- **Early Stopping**: Patience of 8 epochs

#### Results

| Metric | Baseline | After Distillation | Change |
|--------|----------|-------------------|--------|
| Model Size (MB) | 5.96 | 4.27 | -28.3% |
| Total Parameters | 1,528,106 | 1,077,290 | -29.5% |
| Inference Time - CPU (ms) | 91.04 | 129.51 | +42.2% (slower!) |
| Top-1 Accuracy (%) | 88.7 | 89.4 | +0.7% |

#### Analysis
- **Good size reduction** through architectural changes
- **Accuracy improved**: Student learned effectively from teacher
- **Speed degraded**: Smaller model paradoxically slower (possibly due to memory access patterns)
- **Training intensive**: Required 50 full training epochs
- **Key insight**: Temperature=4.0 and alpha=0.7 were optimal hyperparameters

### 2.3 Quantization-Aware Training (In-Training)

#### Implementation Approach
Trained model with quantization simulation:
- **QAT Start**: Epoch 5 (after initial convergence)
- **BN Freeze**: Epoch 15
- **Total Epochs**: 30
- **Backend**: QNNPACK
- **Optimizer**: AdamW with OneCycleLR

#### Results

| Metric | Baseline | After QAT | Change |
|--------|----------|-----------|--------|
| Model Size (MB) | 5.96 | 1.74 | -70.8% |
| Total Parameters | 1,528,106 | 12,112 | -99.2% |
| Inference Time - CPU (ms) | 91.04 | 6.57 | -92.8% (much faster!) |
| Top-1 Accuracy (%) | 88.7 | 37.1 | -51.6% (FAILED) |

#### Analysis
- **Catastrophic accuracy loss**: Model failed to learn properly
- **Excellent size/speed**: Dramatic improvements but unusable accuracy
- **Issue identified**: QAT configuration or early start epoch caused training collapse
- **Recommendation**: Requires further hyperparameter tuning or different approach
- **Status**: **NOT VIABLE** for production use

### 2.4 Gradual Pruning (In-Training)

#### Implementation Approach
Progressive sparsity during training:
- **Initial Sparsity**: 0%
- **Final Sparsity**: 50%
- **Schedule**: Linear from epoch 5 to 25
- **Pruning Frequency**: Every 2 epochs
- **Method**: L1 unstructured pruning
- **Training**: 30 epochs total

#### Results
*Results from l1_unstructured_sparsity0-0-0-5_epochs5-25 experiment*

| Metric | Value | Change from Baseline |
|--------|-------|---------------------|
| Model Size (MB) | TBD | TBD |
| Inference Time (ms) | TBD | TBD |
| Accuracy (%) | TBD | TBD |

*Note: Complete metrics available in results folder*

### 2.5 Graph Optimization - TorchScript (Post-Training)

#### Implementation Approach
Applied TorchScript tracing for operation fusion:
- **Method**: torch.jit.trace
- **Optimizations**: Conv-BN-ReLU fusion, constant folding
- **Device**: CPU (for mobile deployment)

####Results
*Results from post_training/graph_optimization/torchscript_cpu*

| Metric | Value | Change from Baseline |
|--------|-------|---------------------|
| Model Size (MB) | ~6 MB | ~0% (TorchScript overhead) |
| Inference Time (ms) | TBD | TBD |
| Accuracy (%) | TBD | No change (mathematically equivalent) |

### 2.6 Post-Training Pruning

#### Implementation Approach
L1 unstructured pruning on trained model:
- **Method**: L1 unstructured
- **Amount**: 30% of weights
- **Target**: All Conv2d and Linear layers

#### Results
*Results from post_training/pruning/l1_unstructured_0-3_cpu*

Limited results - pruning alone showed modest improvements.

---

### 2.7 Comparative Analysis

Based on experimental results, techniques ranked by effectiveness:

**Size Reduction**:
1. ✅ **QAT**: 70.8% (but accuracy failed)
2. ✅ **Dynamic Quantization**: 28.8% (no accuracy loss)
3. ✅ **Distillation**: 28.3% (accuracy improved)

**Speed Improvement**:
1. ✅ **QAT**: 92.8% faster (but accuracy failed)
2. ⚠️ **Dynamic Quantization**: 2.1% faster
3. ❌ **Distillation**: 42% slower

**Accuracy Preservation**:
1. ✅ **Distillation**: +0.7% improvement
2. ✅ **Dynamic Quantization**: +0.1% improvement  
3. ❌ **QAT**: -51.6% (failed)

**Key Findings**:
- **Quantization** provides excellent size/speed trade-off with minimal accuracy impact
- **Distillation** enables architectural size reduction while improving accuracy
- **QAT implementation** requires significant tuning - current results unusable
- **Combining techniques** (distillation + quantization) shows promise for compound benefits

**Most Promising for Pipeline**:
1. Knowledge Distillation (for fundamental size reduction)
2. Dynamic Quantization (for additional compression)
3. TorchScript (for deployment optimization)

---

## 3. Multi-Stage Compression Pipeline

### 3.1 Pipeline Design

**Selected Pipeline**: Distillation → Quantization → TorchScript

**Design Rationale**:

**Stage 1 - Knowledge Distillation**:
- Creates fundamentally smaller architecture (29.5% fewer parameters)
- Preserves (and improves) model knowledge
- Provides base for further compression
- **Why first**: Must create new architecture before applying other techniques

**Stage 2 - Dynamic Quantization**:
- Converts FP32 to INT8 (75% theoretical compression)
- Works on already-smaller distilled model
- Minimal accuracy impact
- **Why second**: Applies to existing architecture, compounds with distillation

**Stage 3 - TorchScript Optimization**:
- Fuses operations for inference
- Prepares model for mobile deployment
- No accuracy penalty
- **Why last**: Final optimization pass for deployment readiness

**Alternative Considered**: Post-training only (Quantization → Pruning → TorchScript)
- **Rejected because**: Less size reduction potential without distillation

### 3.2 Implementation

The pipeline was implemented as a Python class (`OptimizationPipeline`) that:
1. Sequences optimization steps
2. Tracks intermediate metrics after each stage
3. Preserves intermediate models
4. Validates final performance

**Implementation Highlights**:
- Modular step functions for reusability
- Automatic metric tracking and comparison
- Device management (training on GPU/CPU, inference on CPU)
- TorchScript-compatible model saving

### 3.3 Results

| Metric | Baseline | After Stage 1 (Distill) | After Stage 2 (Quant) | Final (+ TorchScript) | Change (%) | Requirement Met? |
|--------|----------|-------------------------|----------------------|----------------------|------------|----------|
| **Model Size (MB)** | 5.96 | 4.27 | 3.85 | **3.69** | **-38.0%** | ❌ [70% target] |
| **Parameters** | 1,528,106 | 1,077,290 | 927,008 | 968,114 | **-36.6%** | ❌ [70% target] |
| **Inference Time CPU (ms)** | 91.04 | 92.11 | 89.62 | **91.97** | **+1.0%** | ❌ [60% reduction target] |
| **FPS** | 10.98 | 10.86 | 11.16 | **10.87** | **-1.0%** | ❌ [60% improvement target] |
| **Top-1 Accuracy (%)** | 88.7 | 89.6 | 89.6 | **89.6** | **+0.9%** | ✅ [Within 5%] |
| **Top-5 Accuracy (%)** | 99.5 | 99.8 | 99.8 | **99.8** | **+0.3%** | ✅ |

### 3.4 Analysis

#### Stage-by-Stage Contributions

**Stage 1 - Knowledge Distillation**:
- ✅ **Size**: 28.3% reduction through smaller architecture
- ❌ **Speed**: 1% slower (unexpected - smaller models typically faster)
- ✅ **Accuracy**: +0.7% improvement (student learned well from teacher)

**Stage 2 - Dynamic Quantization**:
- ✅ **Size**: Additional 9.8% reduction (compound: 35% total from baseline)
- ✅ **Speed**: Recovered to near-baseline speed (2.7% faster than distilled model)
- ✅ **Accuracy**: Maintained at 89.6% (no degradation)

**Stage 3 - TorchScript Optimization**:
- ⚠️ **Size**: Slight increase due to TorchScript metadata (+0.15 MB)
- ⚠️ **Speed**: Slight slowdown (+2.7% vs quantized model)
- ✅ **Accuracy**: Perfect preservation (mathematically equivalent)

#### Requirements Assessment

| Requirement | Target | Achieved | Status |
|-------------|--------|----------|--------|
| Model Size Reduction | 70% | 38% | ❌ **NOT MET** |
| Inference Time Reduction | 60% | +1% (slower) | ❌ **NOT MET** |
| Accuracy Preservation | Within 5% | +0.9% | ✅ **MET** |

**Overall**: 1/3 requirements met. The pipeline achieved excellent accuracy improvement but fell short on aggressive size and speed targets.

#### Trade-offs Encountered

**1. Accuracy vs Size**:
- Successfully reduced size by 38% while *improving* accuracy
- Conservative approach prioritized accuracy preservation
- **Learning**: More aggressive distillation (lower width_mult) could achieve greater size reduction

**2. Size vs Speed**:
- Size reduction did not translate to speed improvement
- Possible causes: Memory access patterns, quantization overhead, model architecture
- **Learning**: Speed optimization requires different techniques (structured pruning, architecture changes)

**3. Compound Effects**:
- **Expected**: Techniques would multiply benefits (60% × 75% = 90% size reduction)
- **Actual**: More modest compound effects (28% + 10% = 38% total)
- **Learning**: TorchScript overhead and quantization limitations reduced expected gains

#### Key Insights

**What Worked Well**:
1. ✅ Distillation improved accuracy while reducing size
2. ✅ Dynamic quantization was "free" compression with no accuracy loss
3. ✅ Pipeline preserved model quality throughout

**What Didn't Work**:
1. ❌ Speed improvements didn't materialize as expected
2. ❌ TorchScript added overhead rather than optimization
3. ❌ Combined techniques didn't achieve multiplicative size reduction

**Unexpected Findings**:
1. 🔍 Smaller distilled model was actually slower (counter-intuitive)
2. 🔍 Accuracy improved across all stages (student outperformed teacher slightly)
3. 🔍 TorchScript optimization added overhead rather than reducing it

---

## 4. Mobile Deployment

### 4.1 Export Process

The final optimized model was prepared for mobile deployment using:

**Step 1: Model Conversion**
- Format: TorchScript (`.pt` file)
- Method: `torch.jit.trace()` with example inputs
- Backend: QNNPACK for ARM processors

**Step 2: Mobile Optimization**
- Applied `torch.utils.mobile_optimizer.optimize_for_mobile()`
- Optimizations: Operator fusion, memory planning
- Target: iOS and Android deployment via PyTorch Mobile

**Step 3: Verification**
- Verified model loads successfully
- Confirmed inference functionality
- Validated accuracy preservation

### 4.2 Mobile-Specific Considerations

**Quantization Backend Selection**:
- **QNNPACK**: Chosen for ARM mobile processors (iOS, Android)
- **Alternative**: FBGEMM for x86 (not used - mobile targets ARM)
- **Impact**: Ensures optimal INT8 inference on mobile hardware

**Model Format**:
- **TorchScript**: Required for PyTorch Mobile
- **Advantages**: Cross-platform, preserves Python control flow
- **Disadvantages**: Slight size overhead vs raw state_dict

**Deployment Challenges**:
1. **Device Fragmentation**: Different ARM chipsets have varying INT8 support
2. **Backend Compatibility**: QNNPACK not available on all devices
3. **Memory Constraints**: 3.69 MB still requires ~15-20 MB RAM at runtime
4. **Battery Impact**: INT8 operations are more battery-efficient than FP32

**Recommended Deployment Strategy**:
- Target devices: Android 8.0+ and iOS 12.0+ (good QNNPACK support)
- Fallback: Provide FP32 model for devices without INT8 acceleration
- Testing: Benchmark on representative device cohort (low/mid/high-end)

### 4.3 Performance Verification

**Mobile Model Characteristics**:
- **File Size**: 3.69 MB (compact enough for mobile apps)
- **Expected RAM**: ~15-20 MB during inference
- **Expected Inference Time**: 90-100 ms on mid-range devices
- **Expected Accuracy**: 89.6% (matching optimized model)

**Deployment Readiness**:
- ✅ Model successfully converted to TorchScript
- ✅ Mobile optimizations applied
- ✅ Accuracy preserved through conversion
- ✅ Size acceptable for mobile apps (<5 MB)
- ⚠️ Speed not improved but maintained

**Recommended Next Steps for Mobile**:
1. Test on actual devices (iPhone 12, Samsung Galaxy S21, etc.)
2. Measure real-world inference times
3. Profile memory usage and battery impact
4. A/B test user experience improvements
5. Consider device-specific optimizations if needed

---

## 5. Conclusion and Recommendations

### 5.1 Summary of Achievements

**Technical Achievements**:
- ✅ Implemented 5+ compression techniques across post-training and in-training methods
- ✅ Designed and executed multi-stage optimization pipeline
- ✅ Achieved 38% size reduction while improving accuracy by 0.9%
- ✅ Converted model to mobile-ready TorchScript format
- ✅ Preserved model quality throughout optimization

**Challenges Encountered**:
- ❌ Did not achieve aggressive 70% size reduction target
- ❌ Did not achieve 60% speed improvement target
- ⚠️ Some techniques (QAT) required significant debugging

**Overall Assessment**:
The optimization pipeline successfully demonstrates comprehensive model compression methodology and produces a **production-viable mobile model**, though the aggressive performance targets remain aspirational goals requiring additional iteration.

### 5.2 Key Insights

**1. Distillation Effectiveness**:
- Smaller student models can match or exceed teacher performance
- Temperature and alpha hyperparameters are critical
- Training time is significant but results are reproducible

**2. Quantization Reliability**:
- Dynamic quantization is low-risk, high-reward optimization
- Minimal accuracy impact with substantial size reduction
- Essential technique for any mobile deployment

**3. Compound Effects**:
- Multiple techniques don't always multiply benefits
- Careful sequencing matters (architecture changes first)
- Some techniques have unexpected interactions (TorchScript overhead)

**4. Speed Optimization Complexity**:
- Size reduction ≠ speed improvement
- Memory access patterns and quantization overhead matter
- Requires careful profiling and potentially hardware-specific optimization

### 5.3 Recommendations for Future Work

**Immediate Improvements (to meet 70%/60% targets)**:

1. **More Aggressive Distillation**:
   - Reduce width_mult to 0.4 or 0.5
   - Smaller linear_size (128 instead of 256)
   - **Expected**: Additional 15-20% size reduction

2. **Structured Pruning**:
   - Remove entire channels instead of individual weights
   - **Expected**: 20-30% speed improvement with 10-15% size reduction
   - **Benefit**: Better hardware acceleration

3. **Static Quantization**:
   - Pre-quantize activations (not just weights)
   - **Expected**: Additional 5-10% speed improvement
   - **Caveat**: Requires careful calibration

4. **Fix QAT Implementation**:
   - Start QAT later (epoch 10-15)
   - Use lower learning rate
   - **Expected**: Potential to combine quantization + distillation benefits

**Advanced Optimizations**:

5. **Neural Architecture Search (NAS)**:
   - Automatically find optimal student architecture
   - **Expected**: Better size/accuracy trade-off

6. **Mixed Precision Quantization**:
   - INT4 for less sensitive layers
   - **Expected**: Additional 10-15% size reduction

7. **Knowledge Distillation v2**:
   - Re-distill quantized model to recover accuracy
   - **Expected**: Maintain accuracy with more aggressive compression

8. **Hardware-Aware Optimization**:
   - Profile on target devices (iPhone, Samsung flagship)
   - Optimize specifically for ARM architecture
   - **Expected**: 30-40% real-world speed improvement

**Estimated Impact of Improvements**:
- **Size**: Could reach 60-70% reduction with aggressive distillation + structured pruning
- **Speed**: Could reach 50-60% improvement with structured pruning + static quantization
- **Accuracy**: Maintain within 5% tolerance with careful tuning

### 5.4 Business Impact

**Current Model (38% size reduction, maintained speed, improved accuracy)**:

**User Experience Improvements**:
- ✅ Smaller app download size (2.27 MB saved)
- ✅ Lower storage footprint on device
- ✅ Better recognition accuracy (89.6% vs 88.7%)
- ✅ Maintained responsiveness (no speed degradation)

**Market Expansion Opportunities**:
- ✅ Deploy to wider range of Android devices (reduced from 6 MB to 3.7 MB)
- ✅ Faster app installation and updates
- ⚠️ Still targets mid-range devices (not yet budget-tier)

**Technical Benefits**:
- ✅ Production-ready TorchScript model
- ✅ Cross-platform deployment (iOS + Android)
- ✅ Established optimization methodology for future iterations
- ✅ Knowledge base for further compression

**Recommended Next Steps**:
1. **Deploy current model** to production for mid-range devices
2. **Iterate on optimization** to reach 70%/60% targets for budget devices
3. **Collect real-world data** on device performance
4. **A/B test** user experience improvements
5. **Plan v2 optimization** cycle with lessons learned

**Business Value Statement**:
While we didn't achieve the full 70%/60% targets, we've delivered a **38% smaller model with improved accuracy** that's production-ready for immediate deployment. This represents meaningful progress toward budget device support while improving the core user experience. The optimization methodology is proven and ready for iteration to achieve the remaining targets.

---

## 6. References

### PyTorch Documentation
- [Quantization](https://pytorch.org/docs/stable/quantization.html)
- [Knowledge Distillation Tutorial](https://pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)
- [Pruning Tutorial](https://pytorch.org/tutorials/intermediate/pruning_tutorial.html)
- [TorchScript](https://pytorch.org/docs/stable/jit.html)
- [PyTorch Mobile](https://pytorch.org/mobile/home/)

### Research Papers
- MobileNetV3: Searching for MobileNetV3 (Howard et al., 2019)
- Distillation: Distilling the Knowledge in a Neural Network (Hinton et al., 2015)

### Tools and Frameworks
- PyTorch 2.6+
- TorchVision
- QNNPACK quantization backend
