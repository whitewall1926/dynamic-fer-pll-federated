---
name: dfefr-pll-fl-reproduction-plan
overview: 基于论文《Dynamic Facial Expression Recognition through Partial Label Learning and Federated Learning》产出可落地的复现方案，重点覆盖工程实现细节（数据划分、损失函数、训练流程与联邦自适应）。交付形式为结构化章节文档。
todos:
  - id: define-scope
    content: 整理论文复现边界与输入输出定义
    status: completed
  - id: draft-structure
    content: 编写结构化需求文档章节框架
    status: completed
    dependencies:
      - define-scope
  - id: spec-train-flow
    content: 细化数据划分与训练联邦流程规范
    status: completed
    dependencies:
      - draft-structure
  - id: set-metrics
    content: 定义评估指标与复现验收标准
    status: completed
    dependencies:
      - spec-train-flow
  - id: finalize-docs
    content: 整合并定稿需求分析文档集
    status: completed
    dependencies:
      - set-metrics
---

## User Requirements

- 基于已给论文《Dynamic Facial Expression Recognition through Partial Label Learning and Federated Learning》，先完成“需求分析”阶段。
- 本轮核心产出定位为：**论文复现方案（可落地训练流程）**，不进入代码执行与环境改动。
- 分析深度要求聚焦**工程层**：数据划分、标签处理、损失函数、训练流程、联邦阶段设置、评估方式。
- 输出形式要求为**结构化文档（分章节）**，内容可直接指导后续实现。

## Product Overview

- 产物是一份可执行的复现需求说明文档，围绕“PLL + FL 的动态表情识别流程”组织。
- 文档应明确输入（视频/帧与标注）、处理过程（概率标签训练与联邦自适应）、输出（分类结果与指标）。
- 呈现效果为层次清晰、章节化、可检索，关键参数和流程以清单/表格化方式展示，便于直接转化为实现任务。

## Core Features

- 明确复现实验边界：任务定义、数据范围、训练/验证/测试划分原则。
- 明确核心训练链路：基于候选标签掩码构建概率标签（非候选标签置为无穷小后经softmax归一化）、KL损失训练、视频级模型训练步骤。
- 明确联邦自适应链路：本地更新、聚合策略、轮次与参与方设置。
- 明确评估与验收标准：Micro-F1、Macro-F1、类别级表现与复现通过条件。
- 明确风险与约束项：伪标签质量、类别不平衡、个体差异与隐私边界。

## Tech Stack Selection

- 复现实现建议采用：Python + 深度学习训练框架（用于时序表情分类）、实验配置管理（YAML/JSON）与日志记录工具。
- 由于当前工作区仅包含论文PDF、无现有代码框架，方案按“新建复现工程”设计，避免依赖不存在模块。

## Implementation Approach

- 采用两阶段策略：先完成基于概率标签的集中式训练，再在隐私约束下进行联邦自适应微调。
- 关键决策：以概率标签替代硬标签来保留标注不确定性；联邦阶段使用轻量本地更新与统一聚合，降低通信与过拟合风险。
- 性能与可靠性：训练主开销来自视频序列建模；通过固定特征提取、批处理与分阶段训练控制显存与时间成本。

## Implementation Notes

- 保持与论文设定一致的数据划分口径，优先保证可比性，再做扩展实验。
- 先固化评估脚本与指标计算口径，避免后续结果不可对齐。
- 联邦阶段先用小轮次验证收敛趋势，逐步放大参与方与轮数，控制实验爆炸半径。
- 记录每次实验的配置、随机种子与指标，确保可复验与可追踪。

## Architecture Design

- 模块划分：数据处理模块、标签转换模块、集中训练模块、联邦训练模块、评估与报告模块。
- 数据流：原始样本与投票标注 → 候选标签掩码化概率构建（非候选标签置为无穷小并经softmax归一化） → 集中训练 → 联邦本地更新/聚合 → 统一评估输出。

## Directory Structure

## Directory Structure Summary

该方案以“先文档化需求、再进入实现”的顺序推进，先形成可执行复现蓝图。

d:/SAVE/Code/face/
├── docs/
│   └── reproduction-requirements.md  # [NEW] 复现需求主文档。定义任务边界、章节结构、输入输出、验收标准与风险约束。
├── docs/
│   └── experiment-spec.md            # [NEW] 实验规范文档。沉淀数据划分、损失定义、训练参数、联邦设置与评估口径。
└── docs/
└── validation-checklist.md       # [NEW] 验收清单。列出每阶段可验证项、通过阈值、失败排查路径。