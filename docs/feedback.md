# Testing and feedback · 试用与反馈

Use a fresh checkout on Apple Silicon. Install the development extra using the [quickstart](../README.md). Select the CPU explicitly. If Metal is available, repeat on GPU. Each report path must be new.

```bash
git rev-parse HEAD
python -I tools/verify.py cpu --report /tmp/maxwell-cpu.json
python -I tools/verify.py gpu --report /tmp/maxwell-gpu.json
python -I benchmarks/check_examples.py > /tmp/maxwell-examples.json
```

The example replay is optional and longer. The verifier runs the tests and the [API guide](api.md). A zero exit code means the checks passed on that device. The device selector controls MLX. SciPy and NumPy kernels still run on CPU. The report identifies the checkout and installed version separately. If installation fails, report the first failing command and the error without running further steps.

请从干净的仓库副本开始，按[中文安装指南](../README_zh.md)安装。任选一个可用后端，无法运行也可反馈。想复验研究结论，可按[弱模态实验说明](research.md)生成单独结果。填写时请区分个人试用、维护者自测和实际科研使用。未经许可请勿公开未发表的设计或个人信息。

## Return format · 反馈格式

Open a [GitHub issue](https://github.com/mmmlikestomato/maxwell-mlx/issues/new/choose) using the reproduction or bug form, or copy this block. For a support question, describe what you want to do and where you got stuck. Write “unknown” or “not run” where appropriate. A negative result is welcome.

```text
Outcome / 结论 = reproduced | different | blocked | research use
Role / 身份 = independent tester | maintainer | collaborator
Revision / 版本 = commit or tag + installed package version
Environment / 环境 = chip, RAM, OS, Python, MLX, actual device
Question / 研究或使用目的 =
Steps / 复现步骤 = commands, inputs, modified parameters, seed
Reference / 参考值 = source, quantity, unit, tolerance
Observed / 实际值 = value, error, or first failure
Evidence / 证据 = reviewed JSON, minimal example or public link
Impact / 对科研决策的实际影响 =
Request / 希望改进 =
Manuscript permission / 是否允许论文链接和概述此反馈 = no | yes
```

GitHub issues are public regardless of the last entry. Inspect attachments and redact sensitive material. Leave out names and affiliations unless needed. Default to no manuscript reuse. Ask separately before attributing or quoting a person.

## Maintainer response · 维护者闭环

Acknowledge the report and classify it as a support question, installation problem, numerical discrepancy, documentation gap or research application. Try the reported revision first. Record a failing case and a regression check when possible. Keep unresolved cases open with a specific missing observation. Close with a reply using this format.

```text
Issue and status = link / reproduced | needs information | resolved | deferred
Reproduction = revision / device / command / observed result
Decision = cause or uncertainty / chosen change and rationale
Evidence = reference / before / after / test or CI link
Delivery = commit or PR / version / remaining limitations
Independent retest = link or pending
```

Keep maintainer runs separate from external evidence. Never create an issue on behalf of an unconfirmed user or count automation as an independent user.
