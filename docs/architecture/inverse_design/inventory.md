# ID01 现状与复用决定

在[前向清单](../current_state.md)上追加。下列路径相对仓库根或 src/maxwell_mlx。求解器及旧脚本保留。共用工作集中在参数检查、候选比较、预算和归档。

|入口|输入与读出|复用边界|
|---|---|---|
|fdtd/adjoint2d.py 的 value_and_grad、opt/filters.py 的 density_to_eps、examples/01_waveguide_bend_fdtd.py|无量纲密度经滤波投影得到相对介电常数，返回模态功率及设计区梯度|MLX CPU/Metal，旧显式伴随交接后用 mx.vjp 回传。复用导数，更新算法单独选择|
|pngf/optimizers.py 的 run_pngf_dbs、examples/02_splitter_pngf_robust.py|二维二值块到相对介电图，读出双端口功率|保留 CPU 快速试算和提交，通用 DBS 首先使用纯函数，不共享可变引擎状态|
|examples/ga_beam.py 的 evolve|λ 单位的镜像坐标与复电流，方向图为相对功率|选择交叉变异可复用，保留专用晶格修复与 SciPy FDFD 复核|
|examples/horn.py 的 wall、solve、pattern|λ 单位轮廓到角度与归一功率|SciPy 边界积分无显式梯度，交给黑箱搜索|
|examples/demux/run.py 的 adj、examples/demux/diagnose.py 的 validate|µm，150×150 密度，四端口，12 波长含留出|分离短窗搜索与长记录验收，三态分别保留，二值变化无梯度|
