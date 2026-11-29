# Why DDR validation overstated DDR test (post-hoc, exploratory)

## 1. Grade mix by image series and split (DDR, gradable images)

| Split | Series | n | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 | Referable |
|---|---|---|---|---|---|---|---|---|
| train | `007-` series | 5002 | 37% | 6% | 45% | 2% | 9% | 56% |
| train | timestamped | 1258 | 100% | 0% | 0% | 0% | 0% | 0% |
| valid | `007-` series | 1250 | 0% | 10% | 72% | 4% | 15% | 90% |
| valid | timestamped | 1253 | 100% | 0% | 0% | 0% | 0% | 0% |
| test | `007-` series | 847 | 0% | 18% | 46% | 4% | 32% | 82% |
| test | timestamped | 2912 | 65% | 1% | 33% | 1% | 0% | 34% |

In train and validation every timestamped image is grade 0, so the series alone separates most healthy from diseased images.

## 2. v1 performance by series (frozen binary threshold 0.476)

| Split | Series | n | AUROC within series | Sensitivity | Specificity |
|---|---|---|---|---|---|
| valid | ddr007 | 1250 | 0.833 | 90% | 52% |
| valid | ddr_ts | 1253 | n/a (one class) | n/a | 98% |
| test | ddr007 | 847 | 0.857 | 92% | 49% |
| test | ddr_ts | 2912 | 0.864 | 41% | 97% |

## 3. The image series is trivially recognisable

A linear probe on the same frozen features identifies the image source (DDR `007-`, DDR timestamped, APTOS, IDRiD) with **88.7%** 5-fold cross-validated accuracy. Anything correlated with source can be learned as a shortcut.

## 4. Near-duplicates are not the explanation

| Set | Median cosine to nearest DDR-train image | Share above 0.98 |
|---|---|---|
| DDR valid | 0.696 | 0.3% |
| DDR test | 0.700 | 0.2% |
| APTOS | 0.559 | 0.0% |
| IDRiD | 0.573 | 0.0% |
