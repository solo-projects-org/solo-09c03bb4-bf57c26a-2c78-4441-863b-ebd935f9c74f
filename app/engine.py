"""门控线性递归层 · 分片训练核验引擎（零第三方依赖）。

语义约定（与任务边界样例严格一致）
----------------------------------
* 会话有维数 ``D`` 与有限初态 ``s0``（长度 D）。
* 每个整数片号 ``sid`` 对应一个**非空片**；片内步骤按提交顺序排列。
* 每一步为 ``(flag, gate, input, target)``：
  - ``flag ∈ {0,1}``；``flag=1`` 为有效步，``flag=0`` 为填充位，整条跳过，
    查片时该行状态与梯度一律出 0；填充步数值只需有限，且解析时即归零，
    任何算术路径都不可能被它污染；
  - ``gate/input/target`` 为 D 维有限向量（D=1 时允许直接写标量）；
  - 仅对有效步强制 ``gate[d] ∈ [0,1]``。
* 有效步按 ``(片号升序, 片内顺序)`` 串联：

      s_t = diag(g_t) · s_{t-1} + x_t,   s_{-1} = s0
      l_t = 1/2 · Σ_d (s_t[d] - y_t[d])²

  展示损失为**有效步均损** ``L̄ = (1/N) Σ_t l_t``，N 为有效步总数；
  所有展示梯度均为 ``∂L̄/∂参数``。

数值设计（大初态 / 跨量级）
--------------------------
朴素二次型 ``½[H z² + 2 b z + C2]`` 在 ``z`` 很大、真损失很小时会灾难性
相消（1e9 初态下误差可达 1e17，甚至把损算成负数/NaN，把有效状态截成 0）。
本引擎改用**移位二次型**：

    L_seq(z) = ½ Σ_d [ H_d (z_d − μ_d)² + lmin_d ],   lmin_d ≥ 0

* 摘要构造在按 2 的幂缩放后的数值域内、用双分量（TwoSum/TwoProduct）
  补偿算术完成，既不会把 ``g·s + q`` 截成 0，也不让 ``y²`` 上溢；
  只在最外层一次性反缩放/舍入。
* ``μ`` 与仿射偏移 ``Q`` 以双分量 (hi, lo) 保存，评估损失、初态梯度、
  查片残差时先用补偿减法得到准确的 ``z − μ`` / ``s − y``，再做平方，
  因此大初态下仍保留残差与梯度范数，跨量级非零值不被截断。
* 任何将进入状态/损失/梯度的非有限结果，都在改动状态之前转成 4xx 拒收，
  现态保持。

复杂度设计
----------
以片号为键的随机 Treap 每个节点缓存“左子树摘要 + 本片摘要 + 右子树摘要”。
Treap 节点不可变（更新走路径复制），因此任何在摘要复合阶段抛出的
数值拒收都不会留下半改的树：

* 交/换/删：O(D log M)；
* 交换两片：两次换片，O(D log M)；
* 更初态（单步 GD）：O(D)（根摘要已就绪）；
* 查片：前缀/后缀摘要 O(D log M) + 本片局部前向/反向 O(D·k)。

因此定长场景下这些操作不随片数 M 线性扫描全链。
"""

from __future__ import annotations

import math
import random
import sys
from array import array
from typing import Any, Optional

sys.setrecursionlimit(100_000)


# ---------------------------------------------------------------------------
# 双分量补偿算术（hi + lo，约 106 位有效位）
# ---------------------------------------------------------------------------


def _two_sum(a: float, b: float):
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def _quick_two_sum(a: float, b: float):
    s = a + b
    return s, b - (s - a)


_SPLITTER = 134217729.0  # 2**27 + 1


def _two_prod(a: float, b: float):
    """``a·b`` 的 (hi, lo) 精确表示。

    Dekker 拆分要求 ``|a·SPLITTER|`` 不溢出，因此先对极大/极小的操作数
    按 2 的幂归一，拆完再还原；否则 ``1e308·1e308`` 这类中间量会变成
    inf，使误差项变 NaN，进而污染整个摘要。
    """
    p = a * b
    if not math.isfinite(p):
        # 乘积本身已超出双精度：没有可表示的精确和，交由调用方判非有限。
        return p, 0.0
    if p == 0.0:
        return p, 0.0
    # 选择缩放指数，使两个操作数都落在 [2^-100, 2^100] 量级内。
    ea = math.frexp(abs(a))[1] if a != 0.0 else 0
    eb = math.frexp(abs(b))[1] if b != 0.0 else 0
    sa = max(0, ea - 100)
    sb = max(0, eb - 100)
    a_s = math.ldexp(a, -sa) if sa else a
    b_s = math.ldexp(b, -sb) if sb else b
    ca = _SPLITTER * a_s
    ah = ca - (ca - a_s)
    al = a_s - ah
    cb = _SPLITTER * b_s
    bh = cb - (cb - b_s)
    bl = b_s - bh
    e_s = ((ah * bh - a_s * b_s) + ah * bl + al * bh) + al * bl
    try:
        e = math.ldexp(e_s, sa + sb)
    except OverflowError:
        e = math.inf if e_s > 0.0 else -math.inf
    hi, lo = _quick_two_sum(p, e)
    return hi, lo


ZERO_DD = (0.0, 0.0)
ONE_DD = (1.0, 0.0)


def dd_from(x: float):
    return (x, 0.0)


def dd_add(a, b):
    s, e = _two_sum(a[0], b[0])
    e += a[1] + b[1]
    return _quick_two_sum(s, e)


def dd_add_f(a, b: float):
    s, e = _two_sum(a[0], b)
    e += a[1]
    return _quick_two_sum(s, e)


def dd_neg(a):
    return (-a[0], -a[1])


def dd_sub(a, b):
    s, e = _two_sum(a[0], -b[0])
    e += a[1] - b[1]
    return _quick_two_sum(s, e)


def dd_sub_f(a, b: float):
    s, e = _two_sum(a[0], -b)
    e += a[1]
    return _quick_two_sum(s, e)


def dd_mul(a, b):
    p, e = _two_prod(a[0], b[0])
    e += a[0] * b[1] + a[1] * b[0]
    return _quick_two_sum(p, e)


def dd_mul_f(a, b: float):
    p, e = _two_prod(a[0], b)
    e += a[1] * b
    return _quick_two_sum(p, e)


def dd_div_f(a, b: float):
    """(hi+lo)/b。"""
    q1 = a[0] / b
    r = dd_sub(a, dd_mul_f((q1, 0.0), b))
    q2 = (r[0] + r[1]) / b
    return _quick_two_sum(q1, q2)


def dd_div(a, b):
    q1 = a[0] / b[0]
    r = dd_sub(a, dd_mul_f(b, q1))
    q2 = (r[0] + r[1]) / b[0]
    return _quick_two_sum(q1, q2)


def dd_value(a) -> float:
    return a[0] + a[1]


def dd_finite(a) -> bool:
    return math.isfinite(a[0]) and math.isfinite(a[1])


def dd_ldexp(a, e: int):
    def sc(v):
        try:
            return math.ldexp(v, e)
        except OverflowError:
            return math.inf if v > 0.0 else -math.inf
    return (sc(a[0]), sc(a[1]))


def _scaled_sq(coef: float, v: float) -> float:
    """``coef·v²`` 的溢出安全计算；真正超出双精度时抛非有限由调用方检查。"""
    if v == 0.0 or coef == 0.0:
        return 0.0
    m, e = math.frexp(v)          # v = m·2^e，0.5≤|m|<1
    a = coef * m * m
    try:
        return math.ldexp(a, 2 * e)
    except OverflowError:
        return math.inf if a > 0.0 else -math.inf


# ---------------------------------------------------------------------------
# 拒收异常：任何非法输入 / 未知片 / 空步更新 / 非有限结果都抛本异常，
# 调用方不得改动任何状态。
# ---------------------------------------------------------------------------


class RejectError(Exception):
    """操作被拒收；``status`` 为建议 HTTP 状态码。"""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------
# 输入归一化与校验
# ---------------------------------------------------------------------------


def _finite_float(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RejectError(f"{what} 必须是有限数值，收到 {value!r}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise RejectError(f"{what} 超出双精度范围，收到 {value!r}") from exc
    if not math.isfinite(result):
        raise RejectError(f"{what} 必须为有限数，收到 {value!r}")
    return result


def as_vector(raw: Any, dim: int, what: str) -> array:
    """把标量（仅 dim=1）或数值序列归一化为长度 dim 的 ``array('d')``。"""
    if isinstance(raw, bool):
        raise RejectError(f"{what} 必须是长度 {dim} 的有限数值向量")
    if isinstance(raw, (int, float)):
        if dim != 1:
            raise RejectError(f"{what} 维度为 {dim}，不能用标量 {raw!r}")
        return array("d", [_finite_float(raw, what)])
    if isinstance(raw, (list, tuple)):
        if len(raw) != dim:
            raise RejectError(
                f"{what} 长度为 {len(raw)}，与设定维数 {dim} 不一致"
            )
        return array("d", (_finite_float(v, what) for v in raw))
    raise RejectError(f"{what} 必须是数值或长度 {dim} 的数值数组")


def _parse_row(row: Any, dim: int, row_index: int):
    """解析单行步骤，返回 ``(flag, gate, input, target)``（均为 array）。"""
    where = f"第 {row_index + 1} 步"
    if isinstance(row, dict):
        flag = row.get("flag", row.get("f"))
        gate = row.get("gate", row.get("g"))
        inp = row.get("input", row.get("x"))
        target = row.get("target", row.get("y"))
    elif isinstance(row, (list, tuple)):
        if len(row) != 4:
            raise RejectError(
                f"{where} 必须是 [标志, 门控, 输入, 目标] 四元组，"
                f"实际长度 {len(row)}"
            )
        flag, gate, inp, target = row
    else:
        raise RejectError(
            f"{where} 必须是四元组 [flag, gate, input, target] 或对象"
        )

    if isinstance(flag, bool):
        flag = int(flag)
    if not isinstance(flag, int) or flag not in (0, 1):
        raise RejectError(f"{where} 标志必须是 0 或 1，收到 {flag!r}")

    g = as_vector(gate, dim, f"{where} 门控")
    x = as_vector(inp, dim, f"{where} 输入")
    y = as_vector(target, dim, f"{where} 目标")

    if flag == 1:
        for d in range(dim):
            if g[d] < 0.0 or g[d] > 1.0:
                raise RejectError(
                    f"{where} 为有效步，门控各分量必须 ∈ [0,1]，"
                    f"第 {d + 1} 维={g[d]!r}"
                )
    else:
        # 填充步整条跳过：归零后存入，任何算术路径都不可能被它污染。
        for d in range(dim):
            g[d] = 0.0
            x[d] = 0.0
            y[d] = 0.0
    return flag, g, x, y


def parse_steps(raw_steps: Any, dim: int):
    """校验并扁平化一个非空片。

    返回 ``(flags: bytes, g: array('d'), x, y, k)``，数值按
    ``[步0维0..维D-1, 步1...]`` 行主序存放。
    """
    if not isinstance(raw_steps, list) or len(raw_steps) == 0:
        raise RejectError("分片内容必须是非空步骤列表（空片拒收）")
    k = len(raw_steps)
    flags = bytearray(k)
    g = array("d")
    x = array("d")
    y = array("d")
    for i, row in enumerate(raw_steps):
        flag, gv, xv, yv = _parse_row(row, dim, i)
        flags[i] = flag
        g.extend(gv)
        x.extend(xv)
        y.extend(yv)
    return bytes(flags), g, x, y, k


# ---------------------------------------------------------------------------
# 序列摘要：仿射 (P, Q) + 移位二次型 (H, μ, lmin)
# ---------------------------------------------------------------------------


class Summary:
    """一个（子）序列的压缩摘要，全部为 D 维 ``array('d')``。

    * ``n``   : 有效步数；
    * ``P``   : 门控累积乘积，``s_out = P ⊙ z + Q``；
    * ``Q, Qlo`` : 仿射偏移的双分量 (hi, lo)；
    * ``H``   : 损失曲率 ``Σ_k (∏_{u<k} g_u)²``；
    * ``mu, mulo`` : 损失极小点 ``μ = −b/H`` 的双分量 (hi, lo)；
    * ``lmin`` : 序列最小损失 ``L_seq(μ) ≥ 0``。

    序列总损失 ``L_seq(z) = ½ Σ_d [H_d (z_d − μ_d)² + lmin_d]``。
    """

    __slots__ = ("n", "P", "Q", "Qlo", "H", "mu", "mulo", "lmin")

    def __init__(self, n, P, Q, Qlo, H, mu, mulo, lmin):
        self.n = n
        self.P = P
        self.Q = Q
        self.Qlo = Qlo
        self.H = H
        self.mu = mu
        self.mulo = mulo
        self.lmin = lmin


def identity_summary(dim: int) -> Summary:
    one = array("d", [1.0]) * dim
    zero = array("d", [0.0]) * dim
    return Summary(0, one, zero, array("d", zero), zero, zero, zero, zero)


def _check_finite(arr, what: str) -> None:
    for v in arr:
        if v - v != 0.0:  # 是否为有限数（NaN/Inf 均非 0）
            raise RejectError(
                f"{what} 超出双精度可表示范围（结果非有限），已拒收且保持现态",
                400,
            )


def build_summary(entries: list, dim: int) -> Summary:
    """由**有效**步 ``[(g, x, y), ...]`` 构造摘要。

    在 2 的幂缩放域内用双分量补偿算术累积，最后一次性反缩放；
    因而 ``s0`` 达 1e9、整体再乘 ``2^±600`` 时也不会相消成 0 或上溢。
    状态由零初态起步：局部 ``s_k`` 即仿射偏移 ``q_k``，残差 ``r_k = s_k − y_k``
    是真残差，二次型系数量级与真损失一致。
    """
    n = len(entries)
    zero = array("d", [0.0]) * dim
    one = array("d", [1.0]) * dim
    if n == 0:
        return Summary(0, one, zero, array("d", zero), zero, zero, zero, zero)

    # 统一缩放：令所有输入/目标绝对值 < 1（门控本身已在 [0,1]）。
    scale = 0
    for g, x, y in entries:
        for d in range(dim):
            for v in (x[d], y[d]):
                if v != 0.0:
                    e = math.frexp(v)[1]
                    if e > scale:
                        scale = e

    accH = [ZERO_DD] * dim
    accB = [ZERO_DD] * dim
    accL = [ZERO_DD] * dim
    pref = [ONE_DD] * dim       # 前缀门控乘积 p_k
    state = [ZERO_DD] * dim     # 零初态下的局部状态 s_k

    for g, x, y in entries:
        for d in range(dim):
            gd = g[d]
            xd = math.ldexp(x[d], -scale) if x[d] != 0.0 else 0.0
            yd = math.ldexp(y[d], -scale) if y[d] != 0.0 else 0.0
            state[d] = dd_add(dd_mul_f(state[d], gd), (xd, 0.0))
            pref[d] = dd_mul_f(pref[d], gd)
            r = dd_sub_f(state[d], yd)
            accH[d] = dd_add(accH[d], dd_mul(pref[d], pref[d]))
            accB[d] = dd_add(accB[d], dd_mul(pref[d], r))
            accL[d] = dd_add(accL[d], dd_mul(r, r))

    # lmin/μ 在缩放域内保持为双分量，反缩放用 frexp 抵消指数（不实际乘），
    # 仅在最终取值时还原，避免极小量级下溢成 0。
    P = array("d", [0.0]) * dim
    Q = array("d", [0.0]) * dim
    Qlo = array("d", [0.0]) * dim
    H = array("d", [0.0]) * dim
    mu = array("d", [0.0]) * dim
    mulo = array("d", [0.0]) * dim
    lmin = array("d", [0.0]) * dim

    for d in range(dim):
        hdd = accH[d]
        if not dd_finite(hdd) or not dd_finite(accB[d]) or not dd_finite(accL[d]):
            raise RejectError("摘要数值溢出（结果非有限），已拒收且保持现态", 400)
        hv = dd_value(hdd)
        if hv == 0.0:
            m = ZERO_DD
            lval = dd_value(accL[d])
        else:
            m = dd_div(dd_neg(accB[d]), hdd)
            lval = dd_value(dd_sub(accL[d], dd_div(dd_mul(accB[d], accB[d]), hdd)))
        # 反缩放：μ、Q 乘 2^scale；损失（½C2 型）乘 2^{2·scale}。
        m_real = dd_ldexp(m, scale)
        if lval == 0.0:
            l_real = 0.0
        else:
            l_m, l_e = math.frexp(0.5 * lval)
            l_real = math.ldexp(l_m, l_e + 2 * scale)
        P[d] = dd_value(pref[d])
        q_real = dd_ldexp(state[d], scale)
        Q[d] = q_real[0]
        Qlo[d] = q_real[1]
        H[d] = hv
        mu[d] = m_real[0]
        mulo[d] = m_real[1]
        lmin[d] = max(l_real, 0.0)

    _check_finite(H, "损失曲率")
    _check_finite(mu, "损失极小点")
    _check_finite(mulo, "损失极小点")
    _check_finite(lmin, "序列最小损失")
    _check_finite(P, "门控乘积")
    _check_finite(Q, "仿射偏移")
    _check_finite(Qlo, "仿射偏移")
    return Summary(n, P, Q, Qlo, H, mu, mulo, lmin)


def compose(a: Summary, b: Summary, dim: int) -> Summary:
    """复合 ``A`` 后接 ``B``（均按时间顺序），返回新摘要。

    先复合二次型再复合仿射，全部在双分量下完成。``μ_o`` 取两条抛物线的
    曲率加权平均，``lmin_o`` 是若干非负项之和，因此“损耗近 0”时也不相消。
    """
    if a.n == 0:
        return b
    if b.n == 0:
        return a
    P = array("d", [0.0]) * dim
    Q = array("d", [0.0]) * dim
    Qlo = array("d", [0.0]) * dim
    H = array("d", [0.0]) * dim
    mu = array("d", [0.0]) * dim
    mulo = array("d", [0.0]) * dim
    lmin = array("d", [0.0]) * dim
    for d in range(dim):
        pa = a.P[d]
        ha = a.H[d]
        hb = b.H[d]
        qa = (a.Q[d], a.Qlo[d])
        mu_a = (a.mu[d], a.mulo[d])
        mu_b = (b.mu[d], b.mulo[d])

        # 退化分支：某侧与入态无关（H=0），μ 无定义，只需维护 b 与常数。
        # 统一走公式，H_o=0 时 μ_o 取 0、lmin 直接累加（下方精确处理）。
        ho = ha + pa * pa * hb
        lm = a.lmin[d] + b.lmin[d]
        if ho == 0.0:
            mu_o = ZERO_DD
        else:
            # μ_o = [h_a·μ_a + p_a·h_b·(μ_b − q_a)] / h_o
            num = dd_add(dd_mul_f(mu_a, ha),
                         dd_mul_f(dd_sub(mu_b, qa), pa * hb))
            mu_o = dd_div_f(num, ho)
        if not dd_finite(mu_o):
            raise RejectError("损失极小点溢出（结果非有限），已拒收且保持现态", 400)

        # ½ h_a (μ_o − μ_a)² + ½ h_b (p_a·μ_o + q_a − μ_b)²
        da = dd_value(dd_sub(mu_o, mu_a))
        e = dd_value(dd_sub(dd_add(dd_mul_f(mu_o, pa), qa), mu_b))
        term = 0.5 * _scaled_sq(ha, da) + 0.5 * _scaled_sq(hb, e)
        if not math.isfinite(term):
            raise RejectError("序列损失溢出（结果非有限），已拒收且保持现态", 400)
        lm += term

        qo = dd_add(dd_mul(qa, dd_from(b.P[d])), (b.Q[d], b.Qlo[d]))
        if not dd_finite(qo):
            raise RejectError("仿射偏移溢出（结果非有限），已拒收且保持现态", 400)

        P[d] = pa * b.P[d]
        H[d] = ho
        mu[d] = mu_o[0]
        mulo[d] = mu_o[1]
        lmin[d] = max(lm, 0.0)
        Q[d] = qo[0]
        Qlo[d] = qo[1]

    _check_finite(P, "门控乘积")
    _check_finite(H, "损失曲率")
    _check_finite(mu, "损失极小点")
    _check_finite(mulo, "损失极小点")
    _check_finite(lmin, "序列最小损失")
    _check_finite(Q, "仿射偏移")
    _check_finite(Qlo, "仿射偏移")
    return Summary(a.n + b.n, P, Q, Qlo, H, mu, mulo, lmin)


# ---------------------------------------------------------------------------
# 分片与 Treap
# ---------------------------------------------------------------------------


class Shard:
    __slots__ = ("sid", "flags", "g", "x", "y", "k", "valid_n", "summary")

    def __init__(self, sid: int, flags: bytes, g: array, x: array, y: array,
                 k: int, valid_n: int, summary: Summary):
        self.sid = sid
        self.flags = flags
        self.g = g
        self.x = x
        self.y = y
        self.k = k
        self.valid_n = valid_n
        self.summary = summary


class Node:
    """Treap 节点（**不可变**：所有更新都以“路径复制”返回新节点）。

    不可变性保证：任何在摘要复合阶段（如数值溢出）抛出的拒收异常，
    都不会留下被改过一半的树；旧根仍然完整可用，现态保持不变。
    """

    __slots__ = ("sid", "shard", "left", "right", "prio", "agg")

    def __init__(self, sid: int, shard: Shard, prio: int,
                 left: Optional["Node"] = None, right: Optional["Node"] = None):
        self.sid = sid
        self.shard = shard
        self.left = left
        self.right = right
        self.prio = prio
        self.agg = shard.summary


def _mknode(engine: "Engine", sid: int, shard: Shard, prio: int,
            left: Optional[Node], right: Optional[Node]) -> Node:
    node = Node(sid, shard, prio, left, right)
    _pull(engine, node)
    return node


def _pull(engine: "Engine", node: Node) -> None:
    """重算节点子树摘要 = 左 agg + 本片摘要 + 右 agg（严格片号序）。"""
    if node.left is None and node.right is None:
        node.agg = node.shard.summary
        return
    left_agg = node.left.agg if node.left is not None else engine.identity
    right_agg = node.right.agg if node.right is not None else engine.identity
    middle = compose(left_agg, node.shard.summary, engine.dim)
    node.agg = compose(middle, right_agg, engine.dim)


def _insert(engine: "Engine", node: Optional[Node], sid: int,
            shard: Shard) -> Node:
    """按键插入（路径复制）；键已存在则替换该片（换片/交换复用）。"""
    if node is None:
        return _mknode(engine, sid, shard, engine.rng.getrandbits(64), None, None)
    if sid == node.sid:
        return _mknode(engine, sid, shard, node.prio, node.left, node.right)
    if sid < node.sid:
        new_left = _insert(engine, node.left, sid, shard)
        if new_left.prio > node.prio:
            # 右旋：new_left 上升，node 成为其右子。
            moved = _mknode(engine, node.sid, node.shard, node.prio,
                            new_left.right, node.right)
            return _mknode(engine, new_left.sid, new_left.shard, new_left.prio,
                           new_left.left, moved)
        return _mknode(engine, node.sid, node.shard, node.prio,
                       new_left, node.right)
    new_right = _insert(engine, node.right, sid, shard)
    if new_right.prio > node.prio:
        moved = _mknode(engine, node.sid, node.shard, node.prio,
                        node.left, new_right.left)
        return _mknode(engine, new_right.sid, new_right.shard, new_right.prio,
                       moved, new_right.right)
    return _mknode(engine, node.sid, node.shard, node.prio,
                   node.left, new_right)


def _merge(engine: "Engine", a: Optional[Node], b: Optional[Node]) -> Optional[Node]:
    if a is None:
        return b
    if b is None:
        return a
    if a.prio > b.prio:
        return _mknode(engine, a.sid, a.shard, a.prio,
                       a.left, _merge(engine, a.right, b))
    return _mknode(engine, b.sid, b.shard, b.prio,
                   _merge(engine, a, b.left), b.right)


def _erase(engine: "Engine", node: Optional[Node], sid: int):
    if node is None:
        return None, False
    if sid < node.sid:
        new_left, ok = _erase(engine, node.left, sid)
        if not ok:
            return node, False
        return _mknode(engine, node.sid, node.shard, node.prio,
                       new_left, node.right), True
    if sid > node.sid:
        new_right, ok = _erase(engine, node.right, sid)
        if not ok:
            return node, False
        return _mknode(engine, node.sid, node.shard, node.prio,
                       node.left, new_right), True
    return _merge(engine, node.left, node.right), True


# ---------------------------------------------------------------------------
# 核验引擎
# ---------------------------------------------------------------------------


class Engine:
    def __init__(self, dim: int = 1, initial: Any = None, seed: int = 20261210):
        self.rng = random.Random(seed)
        self.root: Optional[Node] = None
        self.shard_count = 0
        self._configure(dim, initial if initial is not None else [0.0] * dim,
                        clear_shards=True)

    def _configure(self, dim: Any, initial: Any, clear_shards: bool) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise RejectError("维数必须是正整数")
        if dim < 1 or dim > 4096:
            raise RejectError("维数必须在 1..4096 之间")
        s0 = as_vector(initial, dim, "初态")
        self.dim = dim
        self.s0 = s0
        self.identity = identity_summary(dim)
        if clear_shards:
            self.root = None
            self.shard_count = 0

    # -- 会话配置 -----------------------------------------------------------

    def _validate_initial(self, s0: array) -> None:
        """新初态下若损/梯度非有限，则拒收（不改状态）。"""
        root = self.root_summary()
        if root.n == 0:
            return
        self._loss_grad_for(root, s0)

    def reset_session(self, dim: int, initial: Any) -> dict:
        """设维数 + 有限初态并重置（维数变化会清空已交分片）。"""
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise RejectError("维数必须是正整数")
        if dim < 1 or dim > 4096:
            raise RejectError("维数必须在 1..4096 之间")
        s0 = as_vector(initial, dim, "初态")
        # 先全部校验，再落状态，保证拒收时现态保持。
        self.dim = dim
        self.s0 = s0
        self.identity = identity_summary(dim)
        self.root = None
        self.shard_count = 0
        return self.dashboard()

    def reset_initial(self, initial: Any) -> dict:
        """仅重置初态（维数与分片保持不变）。"""
        s0 = as_vector(initial, self.dim, "初态")
        self._validate_initial(s0)
        self.s0 = s0
        return self.dashboard()

    # -- 分片变更 -----------------------------------------------------------

    def _make_shard(self, sid: int, raw_steps: Any) -> Shard:
        flags, g, x, y, k = parse_steps(raw_steps, self.dim)
        entries = []
        d = self.dim
        for i in range(k):
            if flags[i] != 1:
                continue
            off = i * d
            entries.append((
                array("d", g[off:off + d]),
                array("d", x[off:off + d]),
                array("d", y[off:off + d]),
            ))
        summary = build_summary(entries, d)
        valid_n = sum(1 for f in flags if f == 1)
        return Shard(sid, flags, g, x, y, k, valid_n, summary)

    def find_node(self, sid: int) -> Optional[Node]:
        node = self.root
        while node is not None:
            if sid == node.sid:
                return node
            node = node.left if sid < node.sid else node.right
        return None

    def submit(self, sid: int, raw_steps: Any) -> dict:
        """交片：按整数片号新增非空片；片号已存在则拒收。"""
        self._check_sid(sid)
        if self.find_node(sid) is not None:
            raise RejectError(
                f"片号 {sid} 已存在；交片用于新增，覆盖请使用换片", 409
            )
        shard = self._make_shard(sid, raw_steps)  # 校验通过后才动树
        self.root = _insert(self, self.root, sid, shard)
        self.shard_count += 1
        try:
            return self.dashboard()
        except RejectError:
            self.root, _ = _erase(self, self.root, sid)
            self.shard_count -= 1
            raise

    def replace(self, sid: int, raw_steps: Any) -> dict:
        """换片：整体替换已存在片号的内容；未知片号拒收。"""
        self._check_sid(sid)
        node = self.find_node(sid)
        if node is None:
            raise RejectError(f"未知片号 {sid}，换片拒收且现态保持", 404)
        old = node.shard
        shard = self._make_shard(sid, raw_steps)
        self.root = _insert(self, self.root, sid, shard)
        try:
            return self.dashboard()
        except RejectError:
            self.root = _insert(self, self.root, sid, old)
            raise

    def upsert(self, sid: int, raw_steps: Any) -> dict:
        """交/换合一：存在即替换，不存在即新增。"""
        self._check_sid(sid)
        node = self.find_node(sid)
        existed = node is not None
        old = node.shard if node is not None else None
        shard = self._make_shard(sid, raw_steps)
        self.root = _insert(self, self.root, sid, shard)
        if not existed:
            self.shard_count += 1
        try:
            return self.dashboard()
        except RejectError:
            if existed:
                self.root = _insert(self, self.root, sid, old)
            else:
                self.root, _ = _erase(self, self.root, sid)
                self.shard_count -= 1
            raise

    def delete(self, sid: int) -> dict:
        """删片：删除已存在片；删未知片拒收并保现态。"""
        self._check_sid(sid)
        node = self.find_node(sid)
        if node is None:
            raise RejectError(f"未知片号 {sid}，删片拒收且现态保持", 404)
        old = node.shard
        self.root, ok = _erase(self, self.root, sid)
        if not ok:  # 理论不可达
            raise RejectError(f"片号 {sid} 删除失败", 404)
        self.shard_count -= 1
        try:
            return self.dashboard()
        except RejectError:
            self.root = _insert(self, self.root, sid, old)
            self.shard_count += 1
            raise

    def swap(self, a: int, b: int) -> dict:
        """交换两个已存在片号的内容（片号键不变，串联顺序随片号）。"""
        self._check_sid(a)
        self._check_sid(b)
        if a == b:
            return self.dashboard()
        na = self.find_node(a)
        nb = self.find_node(b)
        if na is None or nb is None:
            missing = a if na is None else b
            raise RejectError(
                f"交换需要两个均存在的片号，未知片号 {missing}", 404
            )
        shard_a = na.shard
        shard_b = nb.shard
        # 两次按键替换，路径摘要各自重算，复杂度 O(D log M)。
        self.root = _insert(self, self.root, a, shard_b)
        self.root = _insert(self, self.root, b, shard_a)
        try:
            return self.dashboard()
        except RejectError:
            self.root = _insert(self, self.root, a, shard_a)
            self.root = _insert(self, self.root, b, shard_b)
            raise

    @staticmethod
    def _check_sid(sid: Any) -> None:
        if isinstance(sid, bool) or not isinstance(sid, int):
            raise RejectError("片号必须是整数")
        if sid < -2 ** 53 or sid > 2 ** 53:
            raise RejectError("片号超出安全整数范围")

    # -- 汇总与梯度 ---------------------------------------------------------

    def root_summary(self) -> Summary:
        return self.root.agg if self.root is not None else self.identity

    def _loss_grad_for(self, root: Summary, s0: array):
        """对给定摘要与初态求 ``(均损, 初态均梯度, N)``；非有限则拒收。"""
        n = root.n
        if n == 0:
            return None, None, 0
        total = ZERO_DD
        grads = []
        for i in range(len(s0)):
            diff = dd_sub((s0[i], 0.0), (root.mu[i], root.mulo[i]))
            sq = dd_mul(diff, diff)
            term = dd_add_f(dd_mul_f(sq, 0.5 * root.H[i]), root.lmin[i])
            total = dd_add(total, term)
            grads.append(dd_value(dd_mul_f(diff, root.H[i])))
        avg = dd_value(total) / n
        if not math.isfinite(avg):
            raise RejectError(
                "损失超出双精度范围（结果非有限），已拒收且保持现态", 400
            )
        grad_out = array("d", [0.0]) * len(s0)
        for i, g in enumerate(grads):
            v = g / n
            if not math.isfinite(v):
                raise RejectError(
                    "初态梯度超出双精度范围（结果非有限），已拒收且保持现态", 400
                )
            grad_out[i] = v
        return avg, grad_out, n

    def loss_and_initial_grad(self):
        """返回 ``(均损 or None, 初态均梯度 array or None, 有效步数 N)``。"""
        return self._loss_grad_for(self.root_summary(), self.s0)

    def dashboard(self) -> dict:
        avg, grad, n = self.loss_and_initial_grad()
        return {
            "dim": self.dim,
            "initial": list(self.s0),
            "initial_grad": None if grad is None else list(grad),
            "avg_loss": avg,
            "valid_steps": n,
            "shard_count": self.shard_count,
        }

    def apply_gd(self, lr: Any) -> dict:
        """按正步长做**单步**梯度下降更新初态：s0 ← s0 - lr·∂L̄/∂s0。

        无有效步（空步更新）或步长非法时拒收，现态保持；新初态非有限也拒收。
        """
        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise RejectError("梯度下降步长必须是正数")
        try:
            step = float(lr)
        except OverflowError as exc:
            raise RejectError("梯度下降步长超出双精度范围") from exc
        if not math.isfinite(step) or step <= 0.0:
            raise RejectError("梯度下降步长必须是有限正数")
        root = self.root_summary()
        _, grad, n = self._loss_grad_for(root, self.s0)
        if n == 0 or grad is None:
            raise RejectError("当前无有效步，空步更新拒收，初态保持", 409)
        new_s0 = array("d", [0.0]) * self.dim
        for i in range(self.dim):
            diff = dd_sub((self.s0[i], 0.0), (root.mu[i], root.mulo[i]))
            gdd = dd_mul_f(diff, root.H[i] / n)
            v = dd_value(dd_sub((self.s0[i], 0.0), dd_mul_f(gdd, step)))
            if not math.isfinite(v):
                raise RejectError(
                    "更新后的初态非有限（结果非有限），已拒收且保持现态", 400
                )
            new_s0[i] = v
        # 提交前再用新初态验证一遍损/梯度可表示。
        self._loss_grad_for(root, new_s0)
        self.s0 = new_s0
        return self.dashboard()

    # -- 列表与查片 ---------------------------------------------------------

    def shard_meta_list(self) -> list:
        out = []
        stack = []
        node = self.root
        while node is not None or stack:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            out.append({
                "sid": node.sid,
                "steps": node.shard.k,
                "valid_steps": node.shard.valid_n,
            })
            node = node.right
        return out

    def state_view(self) -> dict:
        data = self.dashboard()
        data["shards"] = self.shard_meta_list()
        return data

    def prefix_summary(self, key: int) -> Summary:
        """所有片号 < key 的有效步按序复合摘要。"""
        return self._prefix(self.root, key)

    def _prefix(self, node: Optional[Node], key: int) -> Summary:
        if node is None:
            return self.identity
        if node.sid < key:
            left_agg = node.left.agg if node.left is not None else self.identity
            middle = compose(left_agg, node.shard.summary, self.dim)
            return compose(middle, self._prefix(node.right, key), self.dim)
        return self._prefix(node.left, key)

    def suffix_summary(self, key: int) -> Summary:
        """所有片号 > key 的有效步按序复合摘要（边界为该片末有效步输出）。"""
        return self._suffix(self.root, key)

    def _suffix(self, node: Optional[Node], key: int) -> Summary:
        if node is None:
            return self.identity
        if node.sid > key:
            left_tail = self._suffix(node.left, key)
            middle = compose(left_tail, node.shard.summary, self.dim)
            right_agg = node.right.agg if node.right is not None else self.identity
            return compose(middle, right_agg, self.dim)
        return self._suffix(node.right, key)

    def _incoming(self, pre: Summary) -> list:
        """本片入链状态 z = P_pre ⊙ s0 + Q_pre（双分量）。"""
        out = []
        for i in range(self.dim):
            v = dd_add(dd_mul_f((self.s0[i], 0.0), pre.P[i]),
                       (pre.Q[i], pre.Qlo[i]))
            out.append(v)
        return out

    def inspect(self, sid: int) -> dict:
        """查片：逐行返回状态与门控/输入梯度（均为均损梯度）。

        填充行（flag=0）状态与梯度全部为 0。所有内部前向/反向用双分量
        补偿算术，大初态下的残差、梯度与范数不被截断。
        """
        self._check_sid(sid)
        node = self.find_node(sid)
        if node is None:
            raise RejectError(f"未知片号 {sid}，无法查片", 404)
        shard = node.shard
        d = self.dim
        total_n = self.root_summary().n

        pre = self.prefix_summary(sid)
        z = self._incoming(pre)

        rows: list[dict] = []
        valid_records: list[dict] = []
        cur = list(z)  # 本片第一个有效步之前的状态（dd）

        for i in range(shard.k):
            off = i * d
            gv = array("d", shard.g[off:off + d])
            xv = array("d", shard.x[off:off + d])
            yv = array("d", shard.y[off:off + d])
            base = {
                "index": i,
                "flag": shard.flags[i],
                "gate": list(gv),
                "input": list(xv),
                "target": list(yv),
            }
            if shard.flags[i] == 0:
                base.update({
                    "valid": False,
                    "state": [0.0] * d,
                    "gate_grad": [0.0] * d,
                    "input_grad": [0.0] * d,
                })
                rows.append(base)
                continue

            s_out = [dd_add(dd_mul_f(cur[t], gv[t]), (xv[t], 0.0))
                     for t in range(d)]
            state_vals = [dd_value(v) for v in s_out]
            for v in state_vals:
                if not math.isfinite(v):
                    raise RejectError(
                        "查片状态超出双精度范围（结果非有限），已拒收且保持现态",
                        400,
                    )
            rec = {
                **base,
                "valid": True,
                "state": state_vals,
                "gate_grad": None,
                "input_grad": None,
                "_s": s_out,
                "_g": gv,
                "_y": yv,
            }
            rows.append(rec)
            valid_records.append(rec)
            cur = s_out

        result = {
            "sid": sid,
            "dim": d,
            "total_steps": shard.k,
            "valid_steps": len(valid_records),
            "global_valid_steps": total_n,
            "incoming": [dd_value(v) for v in z],
            "outgoing": None,
            "rows": rows,
        }

        if not valid_records:
            return result

        suf = self.suffix_summary(sid)
        last = valid_records[-1]
        w = last["_s"]
        y_last = last["_y"]
        # δ_k = [(s_k − y_k) + ∂L_down/∂w] / N，
        # ∂L_down/∂w = H_suf⊙(w − μ_suf)（移位二次型的精确导数）。
        delta = []
        for t in range(d):
            r = dd_sub(w[t], (y_last[t], 0.0))
            down = dd_mul_f(dd_sub(w[t], (suf.mu[t], suf.mulo[t])), suf.H[t])
            delta.append(dd_div_f(dd_add(r, down), float(total_n)))

        inv_n = 1.0 / float(total_n)
        for j in range(len(valid_records) - 1, -1, -1):
            rec = valid_records[j]
            s_prev = z if j == 0 else valid_records[j - 1]["_s"]
            gg = [dd_value(dd_mul(delta[t], s_prev[t])) for t in range(d)]
            gx = [dd_value(delta[t]) for t in range(d)]
            for v in gg + gx:
                if not math.isfinite(v):
                    raise RejectError(
                        "查片梯度超出双精度范围（结果非有限），已拒收且保持现态",
                        400,
                    )
            rec["gate_grad"] = gg
            rec["input_grad"] = gx
            if j > 0:
                prev = valid_records[j - 1]
                sp = prev["_s"]
                yp = prev["_y"]
                gj = rec["_g"]
                delta = [
                    dd_add(dd_mul_f(dd_sub(sp[t], (yp[t], 0.0)), inv_n),
                           dd_mul_f(delta[t], gj[t]))
                    for t in range(d)
                ]

        result["outgoing"] = [dd_value(v) for v in w]
        for rec in valid_records:
            for key in ("_s", "_g", "_y"):
                del rec[key]
        return result


# ---------------------------------------------------------------------------
# 任务边界样例（题面给出的数值场景）
# ---------------------------------------------------------------------------

CANONICAL = {
    "dim": 1,
    "initial": [2.0],
    # 刻意先交 2 号、再交 1 号（乱序到达）；1 号片含一个填充行。
    "operations": [
        ("submit", 2, [[1, 0.8, -1, 2]]),
        ("submit", 1, [[1, 0.5, 1, 1], [0, 9, 9, -9]]),
    ],
}


def load_canonical(engine: Engine) -> dict:
    """在给定引擎上复现题面边界样例，返回 GET /api/state 式完整视图。"""
    engine.reset_session(CANONICAL["dim"], CANONICAL["initial"])
    for op, sid, steps in CANONICAL["operations"]:
        getattr(engine, op)(sid, steps)
    return engine.state_view()
