# LIBAD二稿：论文与实现对齐核查

核查对象：用户提供的《二稿.pdf》，以及 `complementary30_fix2`、`mean_supplement_v1`、`fps_conditional30_v1` 等服务器回传材料。PDF文字提取用于逐项对照；本轮没有重新检查页面视觉排版，也没有执行训练、推理、评分、融合评价或bootstrap。

## 结论

主要公式、模型结构、主结果数值、阈值规则和计算开销与源码及返回表格相符，没有发现需要推翻式（2）、（6）—（15）的数学错误。需要补充的是实验划分的分层方式、OCSVM的具体实现、主融合规则的历史记录差异，以及补充研究的事后性质。不能把这些文字补充包装成已完成新的独立测试。

36份被服务器主plan记录的源码/划分文件，当前均与其记录的SHA-256一致，明细见 `reference/source-verification.json`。另一次独立只读核查也确认主结果、校准路径及所检查结果文件一致。此为同一模型系列的临时静态核查，不等于第三方服务器复现验收。

## 已经对齐，不需重新改写

| 项目 | 实际实现 | 核查结论 |
|---|---|---|
| 输入/骨干 | A/B/L；640×512；DINOv3 ViT-S/16；1280×384 patch tokens | 与第3.1、3.2、4.5节一致 |
| 像素处理 | A/B除255，L维持发布尺度；bicubic，antialias=False；灰度复制3通道 | 4.5节已经交代，不能再误写为所有模态统一除255 |
| 特征统计 | TRAIN每实体每输入流抽64位置；VIS A/B共享通道统计，X另算；population std下限10^-3 | 式（2）正确；不是用VAL拟合特征统计 |
| 全局条件 | 4×4平均池化至10×8，再GAP、广播 | 式（3）、（6）、（7）正确 |
| 预测头 | 384→96→96→768；1×1/3×3/1×1；前两层GELU；中间zero padding | 第3.4.1节正确，194,496参数正确 |
| 空间含义 | 每面内部8×6位置预测相同，边界由zero padding产生差异 | 二稿已主动说明；无需重复加免责声明 |
| 余弦残差 | 各向量范数分别clamp到10^-6后相乘 | 式（9）与PyTorch实现相符 |
| 损失 | batch×两面×80位置平均余弦残差 | 式（10）正确 |
| 分支实体分数 | 每面top ceil(.01×80)=1，随后取两面最大 | 式（11）正确；当前就是最大值，不能称其有top-k平均抑噪作用 |
| 优化 | AdamW，50epoch，batch8，wd10^-4，lr10^-3到10^-5；最后一轮checkpoint | 与4.5节一致，未按TEST选择最佳epoch |
| 稳健校准 | 正常VAL的median/max(1.4826MAD,IQR/1.349)，两级退化规则 | 式（12）、（13）一致 |
| 主融合/阈值 | zD与zC均值；VAL linear q.95；≥判异常 | 式（14）、（15）一致 |
| 主结果 | AUROC90.47，AP97.03，FPR9544.53，FPR5.44，recall60.84 | 与返回CSV一致，本轮只读取已存结果 |
| FPS融合 | AUROC90.52，AP97.06，FPR9545.20，recall60.98 | 已放入Table2及5.1；支持条件分支收益不局限于DA-Core，不能声称两基座统计等效 |
| padding | replicate融合AUROC90.10/AP96.85；zero90.47/97.03 | 二稿主文已经报告，旧平台“主文未写”的建议不再适用 |
| bootstrap | 唯一实体共享抽样权重，并另抽VAL重新估计校准；模型固定 | 二稿当前口径基本正确；不能再概括为只重抽TEST或包含重新训练 |
| 组留出 | 11个重叠折；6组TRAIN/3组VAL/2组TEST | 二稿已说明重叠及非独立生产批次 |
| 特征均值RMS | 先按实体及空间求子集通道均值，应用TRAIN统计，再跨384通道求RMS；VIS-A数值按11折平均 | 二稿5.7节已经给出正确计算顺序和统计对象，无须重复加公式 |
| 平移 | resized X图反射填充平移；fresh零平移作对照 | 4.4、5.7当前说明与脚本一致 |
| 计时 | 完整图像读取至报警；30划分×4重复；58.524ms总时延，增加0.449ms | 二稿已报告完整时间，不能再说论文只报额外分支时间 |

实现定位：`conditional.py` 的 `fit_stats/batch/inputs/discrepancy/fit/score`；`dacore.py` 的 `bank_config/fit/score`；`evaluation.py` 的 `robust/calibrate/combine/metrics`；`data.py` 的 `generate_splits`；`extraction.py` 的 `extract/local_teacher`。上述文件均位于 `libad-complementary/src/libad_complementary/`。

## 应修改或补充的段落

只列改动。以下英文可直接复制，表号按当前二稿S1—S11体系；不沿用早期中文稿A表号。

### 1. 第3.3节：具体写明SGDOneClassSVM及输出函数

将“A linear one-class support vector machine ... Its output defines ...”及式（5）后的分数方向说明，合并替换为：

> A linear one-class SVM is fitted to the visible-light and X-ray scores of normal training samples using scikit-learn's SGDOneClassSVM, with ν = 0.5, a maximum of 1,000 iterations, and random state 0. The memory-branch score in Eq. (5) is its score_samples output, with the reference implementation's sign convention retained. The conditional branch does not modify the memory banks or this decision function.

理由：`vendor/decision_fusion.py:25` 使用 `SGDOneClassSVM`，不是默认核OCSVM；`dacore.py:82` 指定参数，`dacore.py:85`、`:102` 直接调用 `score_samples`，不额外取负号。现有文字不算数值错误，此修改让实现可复现。不要自行按普通one-class语义在公式前加负号；那会改变当前实验的分数方向。

### 2. 第3.4.2节：式（9）后标点修正

> Here, ε = 10⁻⁶, and the inner product and norms are computed over feature channels. The residual compares the directions of the observed and predicted features in the standardized feature space.

替换当前“Here, ε = 10⁻⁶. and ...”。公式本身无须修改。

### 3. 第4.1节：补上新增划分的分层抽样

在“The main evaluation comprises ten historical splits and twenty additional splits.”后加：

> The twenty additional splits are generated in two families of ten splits, with normal samples stratified by the dataset's defect-associated source-group label (`class_name`) at both allocation steps. Source groups can therefore occur in the training, validation, and test subsets of a main split. Exact sample assignments are provided with the code.

理由：`data.py:133`以`class_name`构造strata，`:142`、`:143`分别用于两个`train_test_split`。这是主协议与group-held-out协议的实际区别。这里用source group，不把文件夹自动解释成独立产线或生产批次。

### 4. 第4.1/4.2节：解释主融合规则的历史记录差异

这是本轮发现最需要核实开发时序的一项。返回的 `tables/interpretation.json` 将 `real/robust_max vs real/dacore` 标为 `primary_contrast`；同批输出已有robust_mean；后续mean supplement记录为post-hoc，并称保留mean主配置。**这说明记录之间存在主比较称谓差异，单靠这些文件不能证明你因测试结果才选择mean，也不能证明mean在首次查看结果前已经预设。** 不应擅自写成任一确定历史。

若按目前可核实文件进行完整说明，可在4.2融合规则段落后加：

> Both robust maximum and robust mean fusion were evaluated using the same fitted branch scores. The original suite metadata identifies robust maximum versus DA-Core as the primary contrast, whereas this manuscript focuses on robust mean fusion. We retain the complete fusion comparison and treat the later supplementary analyses as post-hoc evaluations on the same benchmark cohort.

这段陈述记录差异，不把它断言为“事先注册”或“事后择优”。若你能提供更早的确切mean预设记录，可以据实改成更具体的开发时序；不要仅为统一口径删除旧记录。第4.1节已保留的“Earlier LIBAD test results informed method development”与此有关，应按实际发生的开发过程表述。**看过测试结果**不自动证明测试样本进入训练；**根据测试表现选择设计**则会影响最终评价的独立性。这两件事应分别说明。

### 5. 第5.8节：标明敏感性研究的事后性质

在宽度/阈值/尺度敏感性讨论开头加一句即可：

> The width, threshold-quantile, and robust-scale comparisons are post-hoc sensitivity analyses; the reference configuration remains width 96, equal-weight mean fusion, and a normal-validation quantile of 0.95.

表S8表注中关于9次运行的说明，若当前没有明确区分层级，补：

> Each width is evaluated on three splits with three training seeds per split. The nine-run standard deviation combines split and training-seed variation; within-split seed variation is reported separately.

理由：`mean_supplement_v1/supplement_plan.json`明确记录post-hoc；容量设计3划分×3seed，不是9份独立测试数据。此句无需在摘要、结论再重复。

### 6. 代码可用性声明：按发布状态选择一句

尚未上传GitHub时：

> The source code, environment specifications, fixed split manifests, and reproduction scripts will be released on GitHub. Pretrained backbone weights and LIBAD images are obtained separately from their original providers.

实际上传以后，将第一句改成：

> The source code, environment specifications, fixed split manifests, and reproduction scripts are available at [insert the actual repository URL].

当前只建立本地发布文件夹，没有代你上传，不要在论文先写不存在的URL。

## 不建议照搬的平台意见

* 不必把MCPF-AD改名为自造的“全局原型条件匹配”。当前global conditional feature prediction可以保留；明确其生成的是条件参考，非细粒度跨模态重建即可，二稿已说明。
* 不要因为FPS和DA-Core均值接近就写“statistically indistinguishable”。标准差重叠不是等效性检验。可以说收益在两个基座上均出现、绝对性能接近。
* 不把λ=.25写成经过验证的部署回退规则。现有实验没有自动漂移检测、自动门控或安全保证；二稿把它列为post-hoc固定权重诊断是合适的。
* 不把源组共享直接断言为“测试数据进入训练”。主划分样本身份有隔离；源组共享与重复使用异常样本限制评价范围，需要披露，不能混为同一个错误。
* 不因FPR95较高而虚构“两级检测已落地”。论文目前讨论初筛与复核的用途，并明确未评估闭环，是合适的。
* 不再追加“边界对照未进主文”“表7缺AP”“只报0.449ms额外时延”之类旧版勘误：当前二稿已处理。
* 特征通道均值RMS的定义也已在当前5.7节补全；0.062/0.284/0.321是VIS-A的11折均值，不是三输入流合并平均，不应套用旧版“定义缺失”意见。
* 不承诺“必过初审”“大修后必收”。当前核查支持方法/表格有证据，不决定期刊审稿结论。

## 公开复现仍有的实际边界

1. 新公共启动器本轮只做静态验证，未服务器重跑。完整raw TIFF→cache→30划分表格的公开包验收仍未完成；已返回的是历史缓存实验和其他成功子实验。
2. TF32关闭、严格确定性和种子不保证跨GPU/依赖版本逐位一致。原代码还特意保留了旧模型初始化的RNG消耗顺序；改成只构造一次预测头会改变初始化，不能称逐位复现。
3. 原始pyproject抽取依赖写`transformers<5`，而实际服务器freeze为5.13.0。公共包在外层提供实际版本并直接使用源码，原36份受保护文件不改写。环境的全新安装尚未在本机进行，依赖冻结记录不是已经验证成功的安装日志。
4. FBR author payload许可限制明显，已从公开包移除；外层适配器需显式提供其原文件。主方法不依赖FBR，这一缺口必须在复现说明写清楚。
5. 当前包不含模型权重、图像、特征缓存或训练checkpoint。原始图像及DINO模型需用户自行获得；如发布训练checkpoint，应另核其来源与许可，而非把私有路径当作下载地址。

## 审计证据类型

主结果：数据集清单GT的实体级判别评价；条件分支训练：正常样本跨模态自监督预测目标；组留出/平移：内部重叠组评价/人工平移扰动；heldout-normal重标定：使用测试正常样本的反事实诊断。后者与正常验证集拟合的正式结果分开。未发现用模型输出伪造GT或把自归一化指标当准确率的证据。
