# Introduction to SGLang-ops

## Latest Updates

- Released optimization patch collection for the community SGLang 5.18.

## Project Introduction

SGLang-ops is a performance improvement project for SGLang inference on the Kunpeng platform. It uses Python code optimization on the CPU side to reduce data transmission between the CPU and GPU, and OS-side optimization to improve throughput. This project provides optimization patches for the community SGLang 0.5.18.

## Directory Structure

```text
sglang/
├── patch                                                                    # Patch file directory
├── docs
│   ├── zh                                                                    # Chinese document directory
│   │   ├── feature_introduction.md                                           # Feature description document
│   │   ├── menu_sglang_ops.md                                                # Document guide
│   │   ├── release_notes.md                                                  # Release notes
│   │   └── user_guide.md                                                     # User guide
│   └── en                                                                    # English document directory
│       ├── feature_introduction.md                                           # Feature description document
│       ├── menu_sglang_ops.md                                                # Document guide
│       ├── release_notes.md                                                  # Release notes
│       └── user_guide.md                                                     # User guide
├── LICENSE                                                                   # Apache License 2.0
├── CC-BY                                                                     # CC BY 4.0 document license
├── README.md                                                                 # Project introduction (Chinese)
└── README_en.md                                                              # Project introduction
```

## Release Notes

For details about the SGLang-ops version description, see [Release Notes](./docs/en/release_notes.md).

## Documents

| Document Name | Description |
| ------------ | ------------ |
| [Release Notes](./docs/en/release_notes.md) | Provides basic information and feature updates of each SGLang-ops version. |
| [Feature Introduction](./docs/en/feature_introduction.md) | Provides SGLang-ops optimization description. |
| [User Guide](./docs/en/user_guide.md) | Provides SGLang-ops optimization usage description. |

## Contribution Statement

We welcome your contributions to the community. If you have any questions/suggestions or want to provide feedback on feature requirements and bug reports, you can submit issues. For details, see the [contribution guideline](https://gitcode.com/boostkit/community/blob/master/docs/contributor/contributing.md). You are also welcome to share insights in [Discussions](https://gitcode.com/boostkit/community/discussions). Thank you for your support.

## Disclaimer

This code repository contributes to the SGLang open-source component. It strictly adheres to the coding style and methods, as well as security design of the native open-source software. Any vulnerability and security issues of the software shall be resolved by the corresponding upstream communities according to their response mechanisms. Please pay attention to the notifications and version updates released by the upstream communities. The Kunpeng computing community does not assume any responsibility for software vulnerabilities and security issues.

## License

This project is released under the Apache License 2.0. For details, see [LICENSE](./LICENSE).
The documents of this project are licensed under CC-BY 4.0. For details, see [LICENSE](./docs/LICENSE).

## Acknowledgments

Thank you to everyone in the community for your PRs. We warmly welcome contributions to SGLang-ops!
