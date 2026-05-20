# 系统架构设计文档

> **文档版本**: v1.0
> **创建日期**: 2026-05-20
> **作者**: 高见远（Gao）— 架构师
> **项目**: llm_lightweight_finetuning
> **状态**: 已完成

---

## 1. 技术选型与设计决策

### 1.1 基座模型选型

| 选型 | 决策 | 理由 |
|------|------|------|
| **主推模型** | Qwen2.5-7B-Instruct | 中文能力强、Apache 2.0开源协议、社区活跃、模型质量高 |
| **LoRA rank** | 32 | 平衡表达能力与训练效率，默认值可配置 |
| **Alpha** | 32 | 与rank同值时scaling=1，简化计算 |
| **Dropout** | 0.05 | 轻微正则化防止过拟合 |

### 1.2 量化方案选型

| 阶段 | 量化方式 | 显存需求 | 适用场景 |
|------|----------|----------|----------|
| **训练** | NF4 4-bit + Double Quantization | ~6-7GB | 消费级GPU可训练 |
| **推理-高性能** | FP16 | ~14GB | 追求质量，24GB显存用户 |
| **推理-均衡** | INT8 | ~8GB | 日常使用首选 |
| **推理-轻量** | INT4 | ~5GB | 极限资源环境 |

### 1.3 训练框架选型

| 组件 | 选型 | 理由 |
|------|------|------|
| **核心框架** | Unsloth | 加速2-5x，显存效率优化，与PEFT完全兼容 |
| **PEFT库** | peft | LoRA等参数高效微调标准库 |
| **Transformer** | transformers | 模型加载/保存/推理的事实标准 |
| **量化支持** | bitsandbytes | NF4量化实现，HuggingFace官方集成 |
| **数据集** | datasets | 高效数据加载与处理 |

### 1.4 开放性问题设计决策（OQ）

| 问题 | 设计决策 | 影响 |
|------|----------|------|
| **OQ-1: 垂直领域** | 设计**领域适配抽象接口**（DomainAdapter），支持灵活切换 | 数据格式与评估指标可配置 |
| **OQ-2: 多轮对话** | **预留接口**，初期实现单轮指令微调，多轮对话通过chat_template支持 | Trainer需支持chat_format参数 |
| **OQ-3: 显存上限** | **配置驱动**，提供12GB/24GB两档预设配置 | configs目录下区分配置 |
| **OQ-4: HuggingFace发布** | **设计ModelCard自动生成**，发布时可一键导出 | utils/model_card.py |
| **OQ-5: WandB集成** | **可选集成**，默认关闭，需要时通过配置开启 | logger.py支持多后端 |
| **OQ-6: 数据版权** | **使用合成示例数据**，规避版权风险 | sample_dataset.py生成演示数据 |

---

## 2. 系统架构图

### 2.1 整体架构（Mermaid）

```mermaid
graph TB
    subgraph User["用户层 (User Layer)"]
        User1[AI开发者]
        User2[算法工程师]
        User3[高校学生]
    end

    subgraph Demo["演示层 (Demo Layer)"]
        Gradio[Gradio Web界面<br/>F006]
    end

    subgraph Inference["推理服务层 (Inference Layer)"]
        ChatEngine[多轮对话引擎<br/>F008]
        ModelLoader[量化模型加载器<br/>F004]
    end

    subgraph Training["训练层 (Training Layer)"]
        QLoRATrainer[QLoRA微调核心<br/>F003]
        Monitor[训练监控<br/>F007]
        HyperSearch[超参搜索<br/>F010]
    end

    subgraph Data["数据层 (Data Layer)"]
        DataLoader[多格式数据加载器<br/>F001]
        DataCleaner[数据清洗引擎<br/>F001]
        DataFormatter[指令格式转换<br/>F002]
        DataAnalyzer[数据统计分析<br/>F009]
    end

    subgraph Eval["评估层 (Evaluation Layer)"]
        Metrics[自动指标计算<br/>F005]
        HumanReview[人工评分<br/>F011]
        ReportGen[报告生成器<br/>F005]
    end

    subgraph Utils["工具层 (Utils Layer)"]
        Config[配置管理]
        Logger[日志工具]
        ModelCard[Model Card生成]
    end

    User1 --> Gradio
    User2 --> Gradio
    User3 --> Gradio

    Gradio --> ChatEngine
    ChatEngine --> ModelLoader

    DataLoader --> DataCleaner
    DataCleaner --> DataFormatter
    DataFormatter --> DataAnalyzer
    DataAnalyzer --> QLoRATrainer

    QLoRATrainer --> Monitor
    QLoRATrainer --> HyperSearch
    QLoRATrainer --> ModelLoader

    Metrics --> ReportGen
    HumanReview --> ReportGen

    Config --> All[所有模块]
    Logger --> All
```

### 2.2 数据流架构（Mermaid）

```mermaid
flowchart LR
    subgraph Input["数据输入"]
        RawJSON[JSON/JSONL/CSV]
        SampleData[示例数据集]
    end

    subgraph Pipeline["数据处理流水线"]
        direction TB
        Load[加载器]
        Clean[清洗]
        Format[格式化]
        Split[分割]
        Analyze[分析]
    end

    subgraph Storage["数据存储"]
        Train[Train集]
        Val[Val集]
        Test[Test集]
    end

    subgraph Training["模型训练"]
        LoadModel[加载基座模型<br/>Qwen2.5-7B]
        Quantize[4bit量化]
        ApplyLoRA[应用LoRA适配器]
        TrainLoop[训练循环]
        SaveAdapter[保存Adapter]
    end

    subgraph Export["模型导出"]
        Merge[合并Base+LoRA]
        HFFormat[HF格式]
        GGUFFormat[GGUF格式]
    end

    subgraph Inference["推理服务"]
        LoadQuant[量化加载]
        Chat[对话生成]
    end

    subgraph Evaluate["效果评估"]
        CalcPPL[计算PPL]
        CalcRouge[计算Rouge/BLEU]
        GenReport[生成报告]
    end

    RawJSON --> Load
    SampleData --> Load
    Load --> Clean
    Clean --> Format
    Format --> Split
    Split --> Train
    Split --> Val
    Split --> Test
    Split --> Analyze

    Train --> LoadModel
    LoadModel --> Quantize
    Quantize --> ApplyLoRA
    ApplyLoRA --> TrainLoop
    TrainLoop --> SaveAdapter

    SaveAdapter --> Merge
    Merge --> HFFormat
    Merge --> GGUFFormat

    HFFormat --> LoadQuant
    GGUFFormat --> LoadQuant
    LoadQuant --> Chat

    Test --> CalcPPL
    Chat --> CalcRouge
    CalcPPL --> GenReport
    CalcRouge --> GenReport
```

---

## 3. 模块详细设计

### 3.1 数据处理模块（data_pipeline）

```
┌─────────────────────────────────────────────────────────────┐
│                    DataPipeline 模块                         │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐      │
│  │   Loader    │───▶│   Cleaner   │───▶│  Formatter  │      │
│  └─────────────┘    └─────────────┘    └─────────────┘      │
│        │                                      │              │
│        ▼                                      ▼              │
│  ┌─────────────┐                      ┌─────────────┐       │
│  │  Analyzer   │◀─────────────────────│   Splitter  │       │
│  └─────────────┘                      └─────────────┘       │
└─────────────────────────────────────────────────────────────┘
```

#### 3.1.1 Loader（数据加载器）

```python
class DataLoader:
    """支持多格式数据加载"""
    
    def load(self, path: str, format: str) -> List[Dict]:
        """
        加载原始数据
        - format: json | jsonl | csv
        - 返回: List[Dict]
        """
    
    def detect_format(self, path: str) -> str:
        """自动检测文件格式"""
```

#### 3.1.2 Cleaner（数据清洗引擎）

```python
class DataCleaner:
    """数据清洗与质量控制"""
    
    def deduplicate(self, data: List[Dict]) -> List[Dict]:
        """基于instruction字段去重"""
    
    def filter_length(self, data: List[Dict], max_len: int) -> List[Dict]:
        """长度过滤（instruction + output < max_len * 0.95）"""
    
    def filter_empty(self, data: List[Dict]) -> List[Dict]:
        """过滤空值和仅空白符的字段"""
    
    def filter_sensitive(self, data: List[Dict]) -> List[Dict]:
        """敏感词过滤"""
    
    def detect_language(self, data: List[Dict]) -> List[Dict]:
        """语言检测，标记非目标语言样本"""
```

#### 3.1.3 Formatter（指令格式转换）

```python
class DataFormatter:
    """支持多种指令数据格式"""
    
    def to_alpaca(self, data: List[Dict]) -> List[Dict]:
        """转换为Alpaca格式"""
    
    def to_sharegpt(self, data: List[Dict]) -> List[Dict]:
        """转换为ShareGPT格式"""
    
    def to_custom(self, data: List[Dict], template: str) -> List[Dict]:
        """自定义模板转换"""
    
    def apply_chat_template(self, data: List[Dict], model_name: str) -> List[Dict]:
        """应用模型对应的chat template"""
```

#### 3.1.4 Analyzer（数据分析器）

```python
class DataAnalyzer:
    """数据质量分析与统计"""
    
    def analyze(self, data: List[Dict]) -> DataStats:
        """生成数据统计报告"""
    
    def plot_distribution(self, data: List[Dict]) -> plt.Figure:
        """绘制长度分布图"""
    
    def check_diversity(self, data: List[Dict]) -> float:
        """计算数据多样性评分"""
```

### 3.2 训练模块（trainer）

```
┌─────────────────────────────────────────────────────────────┐
│                    Trainer 模块                              │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐    ┌─────────────────┐                 │
│  │  QLoRATrainer   │    │  HyperSearch    │                 │
│  │  核心训练器      │    │  超参搜索       │                 │
│  └────────┬────────┘    └─────────────────┘                 │
│           │                                                   │
│           ▼                                                   │
│  ┌─────────────────┐    ┌─────────────────┐                 │
│  │    Monitor      │    │   Checkpoint    │                 │
│  │   训练监控       │    │   管理器         │                 │
│  └─────────────────┘    └─────────────────┘                 │
└─────────────────────────────────────────────────────────────┘
```

#### 3.2.1 QLoRATrainer（QLoRA训练核心）

```python
class QLoRATrainer:
    """QLoRA微调训练器"""
    
    def __init__(self, config: TrainConfig):
        """
        初始化训练器
        - 加载基座模型（4bit量化）
        - 配置LoRA适配器
        - 初始化优化器
        """
    
    def train(self, train_data: List[Dict], val_data: List[Dict]):
        """
        执行训练
        - 支持从checkpoint恢复
        - 支持WandB日志（可选）
        - 定期保存checkpoint
        """
    
    def save_adapter(self, output_dir: str):
        """保存LoRA适配器"""
    
    def merge_and_export(self, output_dir: str, format: str):
        """
        合并并导出模型
        - format: hf | gguf
        """
```

#### 3.2.2 HyperSearch（超参搜索）

```python
class HyperparamSearcher:
    """超参数搜索"""
    
    def grid_search(self, param_grid: Dict, train_fn: Callable):
        """网格搜索"""
    
    def bayesian_search(self, param_space: Dict, train_fn: Callable):
        """贝叶斯优化搜索"""
```

### 3.3 评估模块（evaluator）

```
┌─────────────────────────────────────────────────────────────┐
│                    Evaluator 模块                            │
├─────────────────────────────────────────────────────────────┤
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐   │
│  │    Metrics    │  │ HumanReview   │  │  ReportGen    │   │
│  │  自动指标计算   │  │  人工评分      │  │  报告生成     │   │
│  └───────────────┘  └───────────────┘  └───────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

#### 3.3.1 Metrics（自动指标计算）

```python
class Evaluator:
    """模型效果评估"""
    
    def calc_perplexity(self, model, test_data: List[Dict]) -> float:
        """计算困惑度(Perplexity)"""
    
    def calc_rouge(self, predictions: List[str], references: List[str]) -> Dict:
        """计算ROUGE指标"""
    
    def calc_bleu(self, predictions: List[str], references: List[str]) -> float:
        """计算BLEU分数"""
    
    def compare_models(self, base_model, finetuned_model, test_data: List[Dict]) -> CompareReport:
        """对比评估（微调前 vs 微调后）"""
```

#### 3.3.2 HumanReview（人工评分）

```python
class HumanReview:
    """人工评分工具"""
    
    def rate(self, sample: Dict, rubric: RatingRubric) -> Rating:
        """
        评分维度:
        - 流畅性 (1-5)
        - 准确性 (1-5)
        - 安全性 (1-5)
        """
    
    def batch_rate(self, samples: List[Dict]) -> List[Rating]:
        """批量评分"""
    
    def export_ratings(self, ratings: List[Rating], format: str) -> str:
        """导出评分结果"""
```

### 3.4 推理模块（inference）

```
┌─────────────────────────────────────────────────────────────┐
│                    Inference 模块                            │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐    ┌─────────────────┐               │
│  │   ModelLoader   │    │   ChatEngine     │               │
│  │   量化模型加载   │    │   多轮对话引擎   │               │
│  └────────┬────────┘    └────────┬────────┘               │
│           │                       │                          │
│           └───────────┬───────────┘                          │
│                       ▼                                      │
│              ┌─────────────────┐                              │
│              │  APIServer (P2) │                              │
│              │  REST API服务   │                              │
│              └─────────────────┘                              │
└─────────────────────────────────────────────────────────────┘
```

#### 3.4.1 ModelLoader（量化模型加载）

```python
class ModelLoader:
    """模型加载器，支持多种量化精度"""
    
    def load_fp16(self, model_path: str) -> PreTrainedModel:
        """加载FP16精度模型"""
    
    def load_int8(self, model_path: str) -> PreTrainedModel:
        """加载INT8量化模型"""
    
    def load_int4(self, model_path: str) -> PreTrainedModel:
        """加载INT4量化模型"""
    
    def load_with_adapter(self, base_path: str, adapter_path: str) -> PreTrainedModel:
        """加载基座模型并融合LoRA适配器"""
```

#### 3.4.2 ChatEngine（对话引擎）

```python
class ChatEngine:
    """对话生成引擎"""
    
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.conversation_history: List[Dict] = []
    
    def chat(self, user_input: str, system_prompt: str = None, 
             temperature: float = 0.7, top_p: float = 0.9,
             max_tokens: int = 512) -> Generator[str, None, None]:
        """
        单轮对话生成
        - 支持流式输出
        - 返回Generator用于前端SSE
        """
    
    def multi_turn_chat(self, user_input: str, **kwargs) -> Generator[str, None, None]:
        """
        多轮对话
        - 自动维护历史上下文
        - 支持上下文截断
        """
    
    def clear_history(self):
        """清空对话历史"""
```

### 3.5 工具模块（utils）

```python
class ConfigManager:
    """配置管理"""
    
    def load(self, config_path: str) -> Dict:
        """加载YAML配置"""
    
    def save(self, config: Dict, output_path: str):
        """保存配置"""
    
    def merge_with_cli(self, config: Dict, cli_args: Dict) -> Dict:
        """CLI参数覆盖配置"""

class Logger:
    """日志工具，支持多后端"""
    
    def __init__(self, name: str, use_wandb: bool = False):
        self.logger = get_logger(name)
        self.use_wandb = use_wandb
    
    def log_metrics(self, metrics: Dict, step: int):
        """记录指标"""

class ModelCardGenerator:
    """Model Card自动生成"""
    
    def generate(self, config: TrainConfig, eval_results: EvalReport) -> str:
        """生成标准Model Card文档"""
```

---

## 4. 类关系图（Mermaid）

```mermaid
classDiagram
    class DataLoader {
        +load(path, format) List~Dict~
        +detect_format(path) str
    }
    
    class DataCleaner {
        +deduplicate(data) List~Dict~
        +filter_length(data, max_len) List~Dict~
        +filter_empty(data) List~Dict~
        +filter_sensitive(data) List~Dict~
    }
    
    class DataFormatter {
        +to_alpaca(data) List~Dict~
        +to_sharegpt(data) List~Dict~
        +apply_chat_template(data, model_name) List~Dict~
    }
    
    class DataAnalyzer {
        +analyze(data) DataStats
        +plot_distribution(data) Figure
    }
    
    class DataPipeline {
        -loader: DataLoader
        -cleaner: DataCleaner
        -formatter: DataFormatter
        -analyzer: DataAnalyzer
        +process(input_path, output_path) DatasetSplit
    }
    
    class QLoRATrainer {
        -model: PreTrainedModel
        -tokenizer: PreTrainedTokenizer
        -config: TrainConfig
        +train(train_data, val_data) TrainingResult
        +save_adapter(output_dir)
        +merge_and_export(output_dir, format)
    }
    
    class HyperparamSearcher {
        +grid_search(param_grid, train_fn)
        +bayesian_search(param_space, train_fn)
    }
    
    class ModelLoader {
        +load_fp16(path) PreTrainedModel
        +load_int8(path) PreTrainedModel
        +load_int4(path) PreTrainedModel
        +load_with_adapter(base, adapter) PreTrainedModel
    }
    
    class ChatEngine {
        -model: PreTrainedModel
        -tokenizer: PreTrainedTokenizer
        -history: List~Dict~
        +chat(input, **kwargs) Generator
        +multi_turn_chat(input, **kwargs) Generator
        +clear_history()
    }
    
    class Evaluator {
        +calc_perplexity(model, data) float
        +calc_rouge(preds, refs) Dict
        +compare_models(base, finetuned, data) CompareReport
    }
    
    class HumanReview {
        +rate(sample, rubric) Rating
        +batch_rate(samples) List~Rating~
        +export_ratings(ratings, format) str
    }
    
    class ConfigManager {
        +load(config_path) Dict
        +save(config, output_path)
        +merge_with_cli(config, cli_args) Dict
    }
    
    DataPipeline *-- DataLoader
    DataPipeline *-- DataCleaner
    DataPipeline *-- DataFormatter
    DataPipeline *-- DataAnalyzer
    
    QLoRATrainer --> ModelLoader
    ChatEngine --> ModelLoader
    
    class DomainAdapter {
        <<interface>>
        +preprocess(data) List~Dict~
        +postprocess(output) str
        +get_eval_prompts() List~Dict~
    }
    
    DomainAdapter ..> DataPipeline
    DomainAdapter ..> Evaluator
```

---

## 5. 程序调用时序图（Mermaid）

### 5.1 完整训练流程

```mermaid
sequenceDiagram
    participant User as 用户
    participant Scripts as 执行脚本
    participant DataPipeline as DataPipeline
    participant QLoRATrainer as QLoRATrainer
    participant ModelLoader as ModelLoader
    participant Evaluator as Evaluator
    participant Gradio as Gradio界面

    User->>Scripts: python 01_data_prepare.py --input raw_data.json
    Scripts->>DataPipeline: process(raw_data)
    DataPipeline->>DataLoader: load(input_path)
    DataLoader-->>DataPipeline: raw_data List[Dict]
    DataPipeline->>DataCleaner: deduplicate, filter_length, filter_empty
    DataCleaner-->>DataPipeline: cleaned_data
    DataPipeline->>DataFormatter: to_alpaca(cleaned_data)
    DataPipeline->>DataPipeline: split(train/val/test=8:1:1)
    DataPipeline-->>Scripts: DatasetSplit

    User->>Scripts: python 03_finetune.py --config configs/qwen2.5_7b.yaml
    Scripts->>QLoRATrainer: __init__(config)
    QLoRATrainer->>ModelLoader: load_with_quantization(model_id, nf4=True)
    ModelLoader-->>QLoRATrainer: quantized_model
    QLoRATrainer->>QLoRATrainer: apply_lora_adapter(config.lora)
    QLoRATrainer->>QLoRATrainer: train_loop(train_data, val_data)
    QLoRATrainer-->>Scripts: training_result

    User->>Scripts: python 04_merge_adapter.py --adapter outputs/adapter
    Scripts->>QLoRATrainer: merge_and_export(output_dir, "hf")
    QLoRATrainer-->>Scripts: merged_model_path

    User->>Scripts: python 05_evaluate.py --model merged_model --test data/processed/test.jsonl
    Scripts->>Evaluator: compare_models(base, finetuned, test_data)
    Evaluator-->>Scripts: eval_report
    Scripts->>Evaluator: generate_report(eval_report)
    Evaluator-->>Scripts: report_html

    User->>Scripts: python 07_gradio_demo.py --model merged_model
    Scripts->>ModelLoader: load_with_adapter(base, adapter)
    ModelLoader-->>Gradio: model, tokenizer
    Gradio->>Gradio: 启动Web服务
    User->>Gradio: 输入问题
    Gradio->>ChatEngine: chat(user_input)
    ChatEngine-->>Gradio: stream_response
    Gradio-->>User: 展示回复
```

### 5.2 Gradio推理流程

```mermaid
sequenceDiagram
    participant User as 用户
    participant Gradio as Gradio界面
    participant ChatEngine as ChatEngine
    participant Model as 量化模型
    participant Tokenizer as Tokenizer

    User->>Gradio: 输入问题 + 设置参数(temperature/top_p)
    Gradio->>ChatEngine: chat(question, temperature, top_p)
    ChatEngine->>Tokenizer: apply_chat_template(history + new_input)
    Tokenizer-->>ChatEngine: input_ids, attention_mask
    ChatEngine->>Model: generate(input_ids, **gen_kwargs)
    loop 流式生成
        Model-->>ChatEngine: token
        ChatEngine-->>Gradio: token (SSE)
        Gradio-->>User: 实时显示
    end
    ChatEngine->>ChatEngine: 更新history
    ChatEngine-->>Gradio: complete_response
```

---

## 6. 文件结构

```
llm_lightweight_finetuning/
├── README.md                              # 项目总览与快速开始
├── requirements.txt                       # Python依赖清单
├── pyproject.toml                         # 项目元数据
│
├── configs/                               # 配置文件
│   ├── default_config.yaml               # 默认训练配置（12GB显存）
│   ├── high_mem_config.yaml               # 高显存配置（24GB）
│   ├── qwen2.5_7b.yaml                   # Qwen2.5-7B专用配置
│   └── evaluation_config.yaml            # 评估配置
│
├── scripts/                               # 执行脚本（7个）
│   ├── 01_data_prepare.py                # 数据预处理
│   ├── 02_data_analysis.py                # 数据质量分析
│   ├── 03_finetune.py                     # QLoRA微调训练
│   ├── 04_merge_adapter.py                # 模型合并导出
│   ├── 05_evaluate.py                      # 自动化评估
│   ├── 06_ab_test.py                       # A/B对比评测
│   └── 07_gradio_demo.py                   # Gradio演示界面
│
├── src/                                   # 源代码
│   ├── __init__.py
│   │
│   ├── data_pipeline/                    # 数据处理模块
│   │   ├── __init__.py
│   │   ├── loader.py                     # 多格式数据加载
│   │   ├── cleaner.py                   # 数据清洗引擎
│   │   ├── formatter.py                  # 指令格式转换
│   │   ├── analyzer.py                   # 数据统计分析
│   │   └── splitter.py                   # 数据集分割
│   │
│   ├── trainer/                          # 训练模块
│   │   ├── __init__.py
│   │   ├── qlora_trainer.py              # QLoRA训练核心
│   │   ├── lora_config.py                # LoRA配置管理
│   │   ├── checkpoint.py                 # Checkpoint管理
│   │   └── hyperparam_search.py          # 超参搜索
│   │
│   ├── evaluator/                        # 评估模块
│   │   ├── __init__.py
│   │   ├── metrics.py                    # 自动指标计算
│   │   ├── human_review.py               # 人工评分工具
│   │   └── report_generator.py           # 报告生成
│   │
│   ├── inference/                        # 推理模块
│   │   ├── __init__.py
│   │   ├── model_loader.py               # 量化模型加载
│   │   ├── chat_engine.py                # 多轮对话引擎
│   │   └── api_server.py                 # REST API (P2)
│   │
│   └── utils/                            # 工具模块
│       ├── __init__.py
│       ├── config.py                     # 配置管理
│       ├── logger.py                     # 日志工具
│       ├── model_card.py                 # Model Card生成
│       └── domain_adapter.py             # 领域适配器接口
│
├── data/                                 # 数据目录
│   ├── raw/                              # 原始数据
│   ├── processed/                        # 处理后数据
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   └── test.jsonl
│   └── sample_dataset.jsonl              # 内置示例数据集
│
├── outputs/                              # 输出目录
│   ├── models/                           # 导出的模型权重
│   │   ├── merged_hf/                    # HF格式合并模型
│   │   └── merged_gguf/                 # GGUF格式模型
│   ├── adapters/                        # LoRA适配器
│   │   └── checkpoint-xxx/
│   ├── logs/                            # 训练日志
│   │   ├── training.log
│   │   └── events/                      # TensorBoard/WandB事件
│   └── reports/                          # 评估报告
│       ├── eval_report.html
│       └── ratings.csv
│
├── tests/                               # 测试
│   ├── __init__.py
│   ├── test_data_pipeline.py
│   ├── test_trainer.py
│   ├── test_evaluator.py
│   └── test_inference.py
│
├── docs/                                 # 文档
│   ├── 01_project_overview.md
│   ├── 02_environment_setup.md
│   ├── 03_data_preparation.md
│   ├── 04_qlora_training.md
│   ├── 05_evaluation.md
│   ├── 06_deployment.md
│   └── troubleshooting.md
│
└── docker/                              # Docker部署
    ├── Dockerfile
    └── docker-compose.yml
```

---

## 7. 任务分解表

### 7.1 任务总览

| 任务ID | 任务名称 | 包含文件数 | 优先级 | 依赖 |
|--------|----------|-----------|--------|------|
| T01 | 项目基础设施与配置 | 8 | P0 | 无 |
| T02 | 数据处理模块实现 | 9 | P0 | T01 |
| T03 | QLoRA训练核心实现 | 6 | P0 | T01 |
| T04 | 模型导出与推理模块 | 5 | P0 | T03 |
| T05 | 评估模块与Gradio界面 | 5 | P0 | T04 |

### 7.2 详细任务列表

#### T01：项目基础设施与配置

| 字段 | 内容 |
|------|------|
| **任务ID** | T01 |
| **任务名称** | 项目基础设施与配置 |
| **优先级** | P0 |
| **前置依赖** | 无 |
| **包含文件** | `package.json` → `requirements.txt`, `pyproject.toml`, `configs/default_config.yaml`, `configs/high_mem_config.yaml`, `configs/qwen2.5_7b.yaml`, `configs/evaluation_config.yaml`, `src/__init__.py`, `src/utils/__init__.py`, `src/utils/config.py`, `src/utils/logger.py` |
| **产出** | 完整的项目骨架、依赖清单、配置系统、日志工具 |
| **验收标准** | - requirements.txt可正常安装<br>- 配置文件可正确加载<br>- 日志系统正常工作 |

#### T02：数据处理模块实现

| 字段 | 内容 |
|------|------|
| **任务ID** | T02 |
| **任务名称** | 数据处理模块实现 |
| **优先级** | P0 |
| **前置依赖** | T01 |
| **包含文件** | `src/data_pipeline/__init__.py`, `src/data_pipeline/loader.py`, `src/data_pipeline/cleaner.py`, `src/data_pipeline/formatter.py`, `src/data_pipeline/analyzer.py`, `src/data_pipeline/splitter.py`, `scripts/01_data_prepare.py`, `scripts/02_data_analysis.py`, `data/sample_dataset.jsonl` |
| **产出** | 完整的数据处理流水线，支持多格式加载、清洗、格式化、分析 |
| **验收标准** | - 支持JSON/JSONL/CSV格式加载<br>- 完成去重、长度过滤、敏感词清洗<br>- 支持Alpaca/ShareGPT格式转换<br>- 生成数据质量报告<br>- 内置500条示例数据集 |

#### T03：QLoRA训练核心实现

| 字段 | 内容 |
|------|------|
| **任务ID** | T03 |
| **任务名称** | QLoRA训练核心实现 |
| **优先级** | P0 |
| **前置依赖** | T01 |
| **包含文件** | `src/trainer/__init__.py`, `src/trainer/qlora_trainer.py`, `src/trainer/lora_config.py`, `src/trainer/checkpoint.py`, `src/trainer/hyperparam_search.py`, `scripts/03_finetune.py`, `src/utils/domain_adapter.py` |
| **产出** | QLoRA微调训练器，支持4bit量化训练、LoRA配置、checkpoint管理 |
| **验收标准** | - 4bit量化加载Qwen2.5-7B模型<br>- LoRA适配器正确应用<br>- 支持从checkpoint恢复训练<br>- 训练日志正常输出<br>- 预留领域适配器接口 |

#### T04：模型导出与推理模块

| 字段 | 内容 |
|------|------|
| **任务ID** | T04 |
| **任务名称** | 模型导出与推理模块 |
| **优先级** | P0 |
| **前置依赖** | T03 |
| **包含文件** | `src/inference/__init__.py`, `src/inference/model_loader.py`, `src/inference/chat_engine.py`, `scripts/04_merge_adapter.py`, `src/utils/model_card.py` |
| **产出** | 模型合并导出、量化推理加载、多轮对话引擎、Model Card生成 |
| **验收标准** | - LoRA与基座模型合并导出HF格式<br>- 支持FP16/INT8/INT4三种量化精度加载<br>- 多轮对话历史管理<br>- 流式输出支持<br>- Model Card自动生成 |

#### T05：评估模块与Gradio界面

| 字段 | 内容 |
|------|------|
| **任务ID** | T05 |
| **任务名称** | 评估模块与Gradio界面 |
| **优先级** | P0 |
| **前置依赖** | T04 |
| **包含文件** | `src/evaluator/__init__.py`, `src/evaluator/metrics.py`, `src/evaluator/human_review.py`, `src/evaluator/report_generator.py`, `scripts/05_evaluate.py`, `scripts/06_ab_test.py`, `scripts/07_gradio_demo.py` |
| **产出** | 完整评估体系（自动指标+人工评分）、Gradio演示界面 |
| **验收标准** | - Perplexity/Rouge/BLEU指标计算<br>- 微调前后对比报告<br>- 人工评分界面<br>- Gradio聊天界面支持流式输出<br>- 参数可调节(temperature/top_p/max_tokens) |

---

## 8. 依赖包清单

### 8.1 核心依赖

```
# 深度学习框架
torch>=2.1.0
torchvision>=0.16.0  # 可选，用于数据增强

# Transformer与PEFT
transformers>=4.40.0
peft>=0.10.0
accelerate>=0.28.0

# 量化支持
bitsandbytes>=0.41.0
scipy>=1.11.0  # bitsandbytes依赖

# Unsloth（训练加速）
unsloth @ git+https://github.com/unslothai/unsloth.git
unsloth_zoo>=0.0.1

# 数据处理
datasets>=2.16.0
pandas>=2.1.0
numpy>=1.24.0
pyarrow>=14.0.0

# 评估指标
rouge-score>=0.1.2
bleu>=1.0.1
langdetect>=1.0.9  # 语言检测

# Gradio界面
gradio>=4.19.0

# 配置与日志
pyyaml>=6.0
python-dotenv>=1.0.0
loguru>=0.7.0

# GGUF支持（可选，用于llama.cpp格式导出）
gguf>=0.1.0  # 或使用transformers内置的 GGUF 出支持
```

### 8.2 开发与测试依赖

```
# 测试
pytest>=7.4.0
pytest-cov>=4.1.0
pytest-mock>=3.12.0

# 代码质量
black>=23.0.0
isort>=5.12.0
flake8>=6.1.0
mypy>=1.8.0

# 类型扩展
types-pyyaml>=6.0.0
types-requests>=2.31.0
```

### 8.3 可选依赖

```
# 远程日志（按需安装）
wandb>=0.16.0  # WandB集成（可选）
tensorboard>=2.15.0  # TensorBoard支持

# API服务
fastapi>=0.110.0  # REST API (P2)
uvicorn>=0.27.0
sse-starlette>=2.0.0  # 流式响应

# Docker支持
docker>=7.0.0  # Docker Python SDK
```

---

## 9. 任务依赖图（Mermaid）

```mermaid
graph TD
    T01["T01: 项目基础设施<br/>(requirements.txt, configs/, utils/)"]
    T02["T02: 数据处理模块<br/>(data_pipeline/, scripts/01-02/)"]
    T03["T03: QLoRA训练核心<br/>(trainer/, scripts/03/)"]
    T04["T04: 模型导出与推理<br/>(inference/, scripts/04/)"]
    T05["T05: 评估与Gradio界面<br/>(evaluator/, scripts/05-07/)"]
    
    T02 --> T03
    T03 --> T04
    T04 --> T05
    
    T01 --> T02
    T01 --> T03
    T01 --> T04
    T01 --> T05
```

---

## 10. 共享知识约定

### 10.1 API响应格式

```python
# 统一响应格式
{
    "code": 0,        # 0=成功，非0=失败
    "data": {...},   # 业务数据
    "message": "操作成功"  # 提示信息
}

# 错误响应
{
    "code": 1001,
    "data": None,
    "message": "模型加载失败: 显存不足"
}
```

### 10.2 日志规范

```python
# 日志级别
DEBUG: 10   # 开发调试
INFO: 20    # 一般信息
WARNING: 30 # 警告
ERROR: 40   # 错误
SUCCESS: 25 # 成功（自定义）

# 日志格式
[2026-05-20 10:30:45] [INFO] [trainer] Epoch 1/3 completed, loss=0.123
```

### 10.3 配置约定

```yaml
# 配置文件结构
model:
  name: "Qwen/Qwen2.5-7B-Instruct"
  quant: "nf4"  # nf4 | fp16 | int8 | int4

lora:
  rank: 32
  alpha: 32
  dropout: 0.05
  target_modules: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

training:
  learning_rate: 2e-4
  epochs: 3
  batch_size: 4
  max_seq_len: 2048
  warmup_ratio: 0.1
  gradient_accumulation_steps: 4
  logging_steps: 10
  save_steps: 100
```

### 10.4 数据格式约定

```python
# Alpaca格式（主推）
{
    "instruction": "用户指令",
    "input": "可选的输入上下文",
    "output": "模型输出",
    "system": "可选的系统提示"
}

# 内部处理统一格式
{
    "id": "sample_001",
    "conversations": [
        {"from": "human", "value": "用户输入"},
        {"from": "gpt", "value": "模型输出"}
    ],
    "metadata": {
        "source": "data_source",
        "language": "zh",
        "quality_score": 0.95
    }
}
```

### 10.5 日期与时间格式

- 所有日期存储为 **ISO 8601 UTC** 格式
- 文件命名使用 `YYYYMMDD_HHMMSS` 格式
- 日志时间戳使用 `YYYY-MM-DD HH:MM:SS` 格式

### 10.6 路径约定

```python
# 路径使用 Pathlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CONFIGS_DIR = PROJECT_ROOT / "configs"

# 所有路径使用绝对路径或相对于PROJECT_ROOT
```

---

## 11. 设计决策总结

### 11.1 核心设计原则

| 原则 | 实现方式 |
|------|----------|
| **模块化** | 各模块独立，可单独测试和使用 |
| **可配置** | 所有关键参数通过YAML配置管理 |
| **可扩展** | DomainAdapter接口支持领域定制 |
| **可复现** | 完整的环境配置和文档 |
| **资源友好** | 12GB显存配置为默认，24GB可选 |

### 11.2 关键技术决策

1. **Unsloth作为训练核心**：2-5x加速 + 显存优化，与PEFT完全兼容
2. **Alpaca格式为主**：社区最广泛使用，转换简单
3. **Gradio作为UI**：Python原生，快速构建原型
4. **FFmpeg可选依赖**：仅在需要音频处理时安装
5. **GGUF格式导出可选**：需要时使用transformers内置支持

### 11.3 风险缓解

| 风险 | 缓解措施 |
|------|----------|
| 显存不足 | 默认4bit量化，12GB配置预设 |
| 数据质量差 | 内置数据质检流程和示例数据 |
| 依赖兼容性 | 锁定核心依赖版本 |
| 训练时间过长 | Unsloth加速，文档提供时间预估 |

---

## 12. 附录

### 12.1 显存占用估算

| 模型 | 精度 | 训练显存 | 推理显存 |
|------|------|---------|---------|
| Qwen2.5-7B | FP16 | ~28GB | ~14GB |
| Qwen2.5-7B | INT8 | ~16GB | ~8GB |
| Qwen2.5-7B | NF4 (QLoRA) | ~6-7GB | ~5GB |

### 12.2 参考资源

- [QLoRA原论文](https://arxiv.org/abs/2305.14314)
- [Unsloth官方文档](https://unsloth.ai/)
- [HuggingFace PEFT](https://huggingface.co/docs/peft)
- [BitsAndBytes量化文档](https://huggingface.co/docs/bitsandbytes)

---

*文档结束*
