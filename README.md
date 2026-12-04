# SGLang介绍

## 最新消息

- 发布针对社区版SGLang 0.5.18的优化补丁合集。

## 项目介绍

SGLang是面向鲲鹏平台的SGLang推理性能提升项目，采用CPU侧Python代码优化、减少CPU与GPU之间数据传输、OS侧调优等手段提升推理吞吐。本项目针对社区版SGLang 0.5.18输出优化补丁。

## 目录结构

```text
sglang/
├── patch                                                                    # 补丁文件目录
├── docs
│   ├── zh                                                                    # 中文文档目录
│   │   ├── feature_introduction.md                                           # 特性说明文档
│   │   ├── menu_sglang.md                                                # 文档指南
│   │   ├── release_notes.md                                                  # 版本说明书
│   │   └── user_guide.md                                                     # 用户指南
│   └── en                                                                    # 英文文档目录
│       ├── feature_introduction.md                                           # 特性说明文档
│       ├── menu_sglang.md                                                # 文档指南
│       ├── release_notes.md                                                  # 版本说明书
│       └── user_guide.md                                                     # 用户指南
├── LICENSE                                                                   # Apache License 2.0
├── CC-BY                                                                     # CC BY 4.0 文档许可证
├── README.md                                                                 # 项目说明文档
└── README_en.md                                                              # 英文项目说明文档
```

## 版本说明

SGLang本身的版本说明，具体请参见《[版本说明书](./docs/zh/release_notes.md)》。

## 学习文档

| 资源名称 | 资源简介 |
| ------------ | ------------ |
| 《[版本说明书](./docs/zh/release_notes.md)》 | 提供SGLang每个发布版本的基础信息和特性更新信息。 |
| 《[特性介绍](./docs/zh/feature_introduction.md)》 | 提供SGLang优化说明。 |
| 《[用户指南](./docs/zh/user_guide.md)》 | 提供SGLang优化使用说明。 |

## 贡献声明

欢迎大家为社区做贡献，如果使用过程中有任何问题/建议，或者需要反馈特性需求和bug报告，可以提交issues联系我们，具体贡献方法可参考《[贡献指南](https://gitcode.com/boostkit/community/blob/master/docs/contributor/contributing.md)》。同时也欢迎大家在[讨论专区](https://gitcode.com/boostkit/community/discussions)展开讨论交流。感谢您的支持。

## 免责声明

此代码仓计划参与SGLang开源组件，编码风格遵照原生开源软件，继承原生开源软件安全设计，不破坏原生开源软件设计及编码风格和方式，软件的任何漏洞与安全问题，均由相应的上游社区根据其漏洞和安全响应机制解决。请密切关注上游社区发布的通知和版本更新。鲲鹏计算社区对软件的漏洞及安全问题不承担任何责任。

## 许可证书

本项目采用Apache License 2.0，详见[LICENSE](./LICENSE)文件。
本项目文档适用CC-BY 4.0许可证，具体请参见[LICENSE](./docs/LICENSE)文件。

## 致谢

感谢来自社区的每一个PR，欢迎贡献SGLang！

## 修订记录

| 文档版本 | 发布日期 | 修改说明 |
| -------- | -------- | -------- |
| 01 | 2026-12-03 | 第一次正式发布 |
