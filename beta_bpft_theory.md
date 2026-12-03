# Tempered Bregman Preference Fine-Tuning ($\beta$-BPFT)

> [!NOTE]
> Tài liệu này trình bày khung toán học hoàn chỉnh cho **Preference-based Fine-Tuning** từ dữ liệu SFT chỉ có mẫu dương $(x, y^*) \sim \mathcal{D}$, được phát triển và thẩm định qua phản biện chéo để loại bỏ hoàn toàn bất đẳng thức Jensen, loại bỏ heuristic `stop-gradient`, bảo toàn nghiệm tối ưu, đảm bảo độ mượt toàn cục và thiết lập cận sai số toàn chuỗi $O(T)$ trong MDP.

---

## 1. So sánh tổng quan với SFT, PFT gốc và TBPO

| Khía cạnh | SFT chuẩn | PFT gốc (ACL sub.) | TBPO (ICML 2026) | **$\beta$-BPFT (Đề xuất)** |
| :--- | :---: | :---: | :---: | :---: |
| Dữ liệu yêu cầu | $(x, y^*)$ | $(x, y^*)$ | $(x, y^w, y^l)$ | **$(x, y^*)$** |
| Dùng bất đẳng thức Jensen | Không | 2 lần (ép $0 < \lambda < 1$) | Không | **Không (Exact)** |
| Dùng heuristic `sg` vá gradient | Không | Có (`sg(p_t(1-p_t))`) | Không | **Không** |
| Bảo toàn nghiệm tối ưu $\pi_{\hat\theta} = \pi_E$ | Có | Không bảo toàn cho $\widetilde{L}_t$ | Có (cần cặp $y^w, y^l$) | **Có (Định lý 1)** |
| Độ mượt toàn cục (Logits Smoothness) | $1/2$-smooth | Nổ khi $p_t \to 1$ nếu không vá | Tùy chọn $h$ | **$(1 + \beta/2)$-smooth (Định lý 2)** |
| Độ phẳng chọn lọc OOD (Flatness) | Không | Heuristic | Không chứng minh | **Dị hướng theo $r_{\text{OOD}}^{-\beta}$ (Định lý 3)** |
| Cận sai số quỹ đạo MDP | $O(T)$ | Truncated MDP | Trajectory ratio | **$O(T)$ chặt với hệ số $\frac{\kappa + M^\beta}{\kappa}$ (Định lý 4)** |
| Generalization so với SFT | Tối ưu tại $\tau = 0$ (Cramér–Rao) | Chưa chứng minh | Chưa chứng minh | **Thắng chặt SFT khi $\tau > \tau^*$ trên cùng Test KL Risk (Định lý 5)** |

---

## 2. Thiết lập bài toán & Hàm sinh Tempered Logistic Bregman

### 2.1. Mô hình MDP tự hồi quy và Tỷ số mật độ
Xét quá trình sinh tự hồi quy như một Markov Decision Process (MDP) với tập từ vựng hữu hạn $\mathcal{V}$:
- Trạng thái tại bước $t$: $s_t = (x, y^*_{<t})$, với $y^*_{<t} = (y^*_1, \dots, y^*_{t-1})$.
- Hành động tại bước $t$: $a_t = y_t \in \mathcal{V}$, hành động chuyên gia là $a_t^* = y_t^* \sim \pi_E(\cdot \mid s_t)$.
- Chính sách huấn luyện: $\pi_\theta(\cdot \mid s_t) = \text{softmax}(z_\theta(s_t))$, với logits $z_\theta \in \mathbb{R}^{|\mathcal{V}|}$.
- Chính sách tham chiếu đóng băng (pretrained): $\pi_{\text{ref}}(\cdot \mid s_t)$, thỏa điều kiện hỗ trợ $\text{supp}\big(\pi_E(\cdot \mid s_t)\big) \subseteq \text{supp}\big(\pi_{\text{ref}}(\cdot \mid s_t)\big)$ (luôn đúng với LLM softmax).

Tại mỗi bước $t$ và mọi token $v \in \mathcal{V}$, định nghĩa **tỷ số mật độ thực** và **tỷ số mật độ mô hình**:
$$
r_{\text{data}}(v \mid s_t) := \frac{\pi_E(v \mid s_t)}{\pi_{\text{ref}}(v \mid s_t)}, \qquad r_\theta(v \mid s_t) := \frac{\pi_\theta(v \mid s_t)}{\pi_{\text{ref}}(v \mid s_t)}.
$$

> [!TIP]
> **Liên hệ với Preference Learning & Soft-MDP:**
> Nếu phần thưởng ngầm tại bước $t$ là $r^*(s_t, a) = \log r_{\text{data}}(a \mid s_t)$, thì nghiệm tối ưu của bài toán KL-regularized MDP ($\max_\pi \mathbb{E}_\pi[r^*(s_t, a)] - D_{\text{KL}}(\pi \| \pi_{\text{ref}})$) chính là $\pi_{\theta^*} = \pi_E$. Đồng thời, trong bài toán phân biệt ưu tiên (Bradley–Terry / NCE) giữa mẫu chuyên gia $a \sim \pi_E$ và mẫu nền $a' \sim \pi_{\text{ref}}$, log-odds ưu tiên chính bằng $\log r_{\text{data}}(a \mid s_t)$.

### 2.2. Hàm sinh Bregman $h_{\beta, \kappa}(r)$
Với hai siêu tham số **nhiệt độ preference** $\beta \in (0, 1]$ và **prior odds** $\kappa > 0$, ta định nghĩa hàm sinh Bregman $h_{\beta, \kappa}: \mathbb{R}_{>0} \to \mathbb{R}$ thông qua đạo hàm bậc hai dương chặt:
$$
h''_{\beta, \kappa}(r) := \frac{\kappa}{r(\kappa + r^\beta)} > 0, \qquad \forall r > 0.
$$

Từ $h''_{\beta, \kappa}(r)$, tích phân trực tiếp cho **đạo hàm bậc nhất dạng đóng sơ cấp** với mọi $\beta \in (0, 1]$:
$$
h'_{\beta, \kappa}(r) = \int \frac{\kappa}{r(\kappa + r^\beta)}\,dr = \frac{1}{\beta} \log\!\left(\frac{r^\beta}{\kappa + r^\beta}\right) = -\frac{1}{\beta}\,\text{softplus}\!\big(-\beta \log r + \log \kappa\big),
$$
trong đó $\text{softplus}(u) = \log(1 + e^u)$.

Định nghĩa **hàm liên hợp Bregman** $\phi_{\beta, \kappa}(r) := r h'_{\beta, \kappa}(r) - h_{\beta, \kappa}(r)$. Lấy đạo hàm theo $r$ ta có $\phi'_{\beta, \kappa}(r) = r h''_{\beta, \kappa}(r) = \frac{\kappa}{\kappa + r^\beta}$, suy ra (chọn hằng số tích phân sao cho $\phi_{\beta, \kappa}(0) = 0$):
$$
\phi_{\beta, \kappa}(r) = \int_0^r \frac{\kappa}{\kappa + u^\beta}\,du.
$$

Với mọi $\beta = \frac{1}{m}$ ($m \in \mathbb{N}^+$), đặt $t = u^{1/m}$ ($u = t^m, du = m t^{m-1} dt$), tích phân này có **dạng đóng sơ cấp**:
$$
\phi_{1/m, \kappa}(r) = m\kappa \left[ \sum_{j=1}^{m-1} \frac{(-\kappa)^{m-1-j}}{j}\, r^{j/m} + (-\kappa)^{m-1} \log\!\left(1 + \frac{r^{1/m}}{\kappa}\right) \right].
$$

Hai trường hợp đặc biệt gọn nhất:
- **$\beta = 1$ (Logistic / $\kappa$-BPFT):**
  $$
  \phi_{1, \kappa}(r) = \kappa \log\!\left(1 + \frac{r}{\kappa}\right).
  $$
- **$\beta = \frac{1}{2}$ (Square-Root Tempered BPFT — Khuyến nghị tiêu chuẩn):**
  $$
  \phi_{1/2, \kappa}(r) = 2\kappa\sqrt{r} - 2\kappa^2 \log\!\left(1 + \frac{\sqrt{r}}{\kappa}\right).
  $$

### 2.3. Rút gọn thành Hàm mất mát Khả tính Chính xác (Exact Tractable Loss)
Xét khoảng cách Bregman density-ratio matching tại bước $t$ trên phân phối nền $\pi_{\text{ref}}(\cdot \mid s_t)$:
$$
\begin{aligned}
D_{h_{\beta, \kappa}}\!\big(r_{\text{data}}(\cdot \mid s_t) \,\|\, r_\theta(\cdot \mid s_t)\big)
&= \mathbb{E}_{v \sim \pi_{\text{ref}}(\cdot \mid s_t)} \!\left[ h_{\beta, \kappa}(r_{\text{data}}) - h_{\beta, \kappa}(r_\theta) - h'_{\beta, \kappa}(r_\theta)\big(r_{\text{data}} - r_\theta\big) \right] \\
&= \mathbb{E}_{v \sim \pi_{\text{ref}}(\cdot \mid s_t)} \!\left[ -h'_{\beta, \kappa}(r_\theta(v))\, r_{\text{data}}(v) \right] + \mathbb{E}_{v \sim \pi_{\text{ref}}(\cdot \mid s_t)} \!\left[ \phi_{\beta, \kappa}(r_\theta(v)) \right] + C(s_t),
\end{aligned}
$$
trong đó $C(s_t) := \mathbb{E}_{v \sim \pi_{\text{ref}}(\cdot \mid s_t)}[h_{\beta, \kappa}(r_{\text{data}}(v))]$ không phụ thuộc vào $\theta$.

Sử dụng đồng nhất thức đổi độ đo $\pi_{\text{ref}}(v \mid s_t)\, r_{\text{data}}(v \mid s_t) = \pi_E(v \mid s_t)$ cho số hạng đầu tiên:
$$
\mathbb{E}_{v \sim \pi_{\text{ref}}(\cdot \mid s_t)} \!\left[ -h'_{\beta, \kappa}(r_\theta(v))\, r_{\text{data}}(v) \right]
= \mathbb{E}_{a_t^* \sim \pi_E(\cdot \mid s_t)} \!\left[ -h'_{\beta, \kappa}(r_\theta(a_t^*)) \right].
$$

Từ đó ta thu được **hàm mất mát chính xác tại bước $t$** (ký hiệu $p_t := \pi_\theta(a_t^* \mid s_t)$ và $p_t^{\text{ref}} := \pi_{\text{ref}}(a_t^* \mid s_t)$):
$$
\ell_{\beta, \kappa}(\theta; s_t, a_t^*) = \underbrace{\frac{1}{\beta}\,\text{softplus}\!\left(-\beta\big(\log p_t - \log p_t^{\text{ref}}\big) + \log \kappa\right)}_{f_+(\theta; s_t, a_t^*)} + \underbrace{\sum_{v \in \mathcal{V}} \pi_{\text{ref}}(v \mid s_t)\,\phi_{\beta, \kappa}\!\left(\frac{\pi_\theta(v \mid s_t)}{\pi_{\text{ref}}(v \mid s_t)}\right)}_{f_-(\theta; s_t)}.
$$

**Hàm mục tiêu toàn chuỗi (tổng tích lũy trên quỹ đạo):**
$$
\mathcal{L}_{\beta, \kappa}^{\text{sum}}(\theta) = \mathbb{E}_{(x, y^*) \sim \mathcal{D}} \!\left[ \sum_{t=1}^T \ell_{\beta, \kappa}(\theta; s_t, a_t^*) \right].
$$

---

## 3. Hệ thống 5 Định lý cốt lõi và Chứng minh tường minh

### Định lý 1 (Exact Optimality & No Spurious Stationary Points in Logits)
Với mọi $\beta \in (0, 1]$ và $\kappa > 0$:
1. **Bảo toàn nghiệm tối ưu ở mức token và toàn chuỗi:**
   $$
   \mathcal{L}_{\beta, \kappa}^{\text{sum}}(\theta) = \mathbb{E}_{(x, y^*) \sim \mathcal{D}} \!\left[ \sum_{t=1}^T D_{h_{\beta, \kappa}}\!\big(r_{\text{data}}(\cdot \mid s_t) \,\|\, r_\theta(\cdot \mid s_t)\big) \right] + C,
   $$
   đạt cực tiểu toàn cục duy nhất tại $\pi_{\hat\theta}(\cdot \mid s_t) = \pi_E(\cdot \mid s_t)$ với mọi $s_t$, kéo theo $\pi_{\hat\theta}(y \mid x) = \prod_{t=1}^T \pi_{\hat\theta}(y_t \mid s_t) = \pi_E(y \mid x)$.
2. **Không tồn tại điểm dừng giả trên không gian logits:** Mọi điểm dừng $z_\theta \in \mathbb{R}^{|\mathcal{V}|}$ thỏa $\nabla_{z_\theta} \mathbb{E}_{a_t^* \sim \pi_E}[\ell_{\beta, \kappa}(z_\theta; s_t, a_t^*)] = 0$ đều là cực tiểu toàn cục $\pi_\theta = \pi_E$.

**Chứng minh.**
1. Vì $h''_{\beta, \kappa}(r) > 0$ với mọi $r > 0$, hàm sinh $h_{\beta, \kappa}$ lồi chặt, nên phân kỳ Bregman điểm $B_{h_{\beta, \kappa}}(r_{\text{data}}(v) \| r_\theta(v)) \ge 0$ và dấu bằng xảy ra khi và chỉ khi $r_\theta(v) = r_{\text{data}}(v)$ trên toàn bộ support của $\pi_{\text{ref}}(\cdot \mid s_t)$, tức $\pi_\theta(\cdot \mid s_t) = \pi_E(\cdot \mid s_t)$.
2. Xét kỳ vọng $\bar{\ell}(z_\theta) := \mathbb{E}_{a_t^* \sim \pi_E}[\ell_{\beta, \kappa}(z_\theta; s_t, a_t^*)]$. Lấy đạo hàm theo từng phần tử xác suất $\pi_\theta(v)$:
   $$
   \frac{\partial \bar{\ell}}{\partial \pi_\theta(v)} = -h''_{\beta, \kappa}(r_\theta(v))\,\big(r_{\text{data}}(v) - r_\theta(v)\big).
   $$
   Vì $\pi_\theta = \text{softmax}(z_\theta)$ có Jacobian $\frac{\partial \pi_\theta}{\partial z_\theta} = \text{Diag}(\pi_\theta) - \pi_\theta \pi_\theta^\top$ và trên không gian logits hữu hạn $z_\theta \in \mathbb{R}^{|\mathcal{V}|}$ ta luôn có $\pi_\theta(v) > 0, \forall v \in \mathcal{V}$, điều kiện dừng $\nabla_{z_\theta} \bar{\ell}(z_\theta) = 0$ tương đương với tồn tại hằng số $c \in \mathbb{R}$ sao cho:
   $$
   -h''_{\beta, \kappa}(r_\theta(v))\,\big(r_{\text{data}}(v) - r_\theta(v)\big) = c, \qquad \forall v \in \mathcal{V}.
   $$
   Vì $h''_{\beta, \kappa}(r_\theta(v)) > 0$:
   - Nếu $c > 0 \implies r_\theta(v) > r_{\text{data}}(v) \implies \pi_\theta(v) > \pi_E(v)$ với mọi $v \in \mathcal{V} \implies \sum_v \pi_\theta(v) > \sum_v \pi_E(v) = 1$ (vô lý).
   - Nếu $c < 0 \implies \pi_\theta(v) < \pi_E(v)$ với mọi $v \in \mathcal{V} \implies \sum_v \pi_\theta(v) < 1$ (vô lý).

   Do đó bắt buộc $c = 0 \implies r_\theta(v) = r_{\text{data}}(v) \implies \pi_\theta = \pi_E$. *(Lưu ý: trong trường hợp SFT nhãn one-hot có $\text{supp}(\pi_E) \subsetneq \mathcal{V}$, $\bar{\ell}$ không có điểm dừng giả nào trên $\mathbb{R}^{|\mathcal{V}|}$ và mọi dãy giảm gradient với $\nabla_z \bar{\ell} \to 0$ đều hội tụ về biên $\pi_\theta \to \pi_E$).* $\square$

---

### Định lý 2 (Uniform $L$-Smoothness & Bounded Gradient Stability in Logits)
Đặt trọng số preference cục bộ:
$$
w(v) := r_\theta(v) h''_{\beta, \kappa}(r_\theta(v)) = \frac{\kappa}{\kappa + r_\theta(v)^\beta} = \sigma\!\Big(-\beta\big(\log \pi_\theta(v) - \log \pi_{\text{ref}}(v)\big) + \log \kappa\Big) \in (0, 1),
$$
và kỳ vọng $\bar{w} := \mathbb{E}_{u \sim \pi_\theta(\cdot \mid s_t)}[w(u)] \in (0, 1)$. Khi đó với mọi $\beta \in (0, 1]$, $\kappa > 0$ và mọi logits $z_\theta \in \mathbb{R}^{|\mathcal{V}|}$:
1. **Gradient chính xác và triệt tiêu mượt ở biên:**
   $$
   \nabla_{z_\theta} \ell_{\beta, \kappa}(z_\theta) = -w(a_t^*)\big(e_{a_t^*} - \pi_\theta\big) + \pi_\theta \odot \big(w - \bar{w}\mathbf{1}\big),
   $$
   với chuẩn $\ell_1$ bị chặn và triệt tiêu mượt khi $p_t \to 1$:
   $$
   \big\|\nabla_{z_\theta} \ell_{\beta, \kappa}(z_\theta)\big\|_1 \le 2 w(a_t^*)(1 - p_t) + 2(1 - p_t) \xrightarrow{p_t \to 1} 0.
   $$
2. **Độ mượt toàn cục (Uniform $(1 + \beta/2)$-Smoothness):**
   $$
   -\frac{1}{2} I \;\preceq\; \nabla^2_{z_\theta} \ell_{\beta, \kappa}(z_\theta) \;\preceq\; \left(1 + \frac{\beta}{2}\right) I \implies \big\|\nabla^2_{z_\theta} \ell_{\beta, \kappa}(z_\theta)\big\|_{\text{op}} \le 1 + \frac{\beta}{2}.
   $$

**Chứng minh.**
Tách $\ell_{\beta, \kappa}(z_\theta) = f_+(z_\theta) + f_-(z_\theta)$.
1. **Gradient:**
   - Do $\nabla_{z_\theta} \log \pi_\theta(u) = e_u - \pi_\theta$ và $\frac{d}{du}\text{softplus}(u) = \sigma(u)$:
     $$
     \nabla_{z_\theta} f_+ = -\sigma\!\big(-\beta\log r_\theta(a_t^*) + \log \kappa\big)(e_{a_t^*} - \pi_\theta) = -w(a_t^*)(e_{a_t^*} - \pi_\theta).
     $$
   - Với $f_-(z_\theta) = \sum_u \pi_{\text{ref}}(u)\phi_{\beta, \kappa}(r_\theta(u))$, ta có $\frac{\partial f_-}{\partial \pi_\theta(u)} = \phi'_{\beta, \kappa}(r_\theta(u)) = w(u)$, suy ra:
     $$
     \nabla_{z_\theta} f_- = \big(\text{Diag}(\pi_\theta) - \pi_\theta\pi_\theta^\top\big) w = \pi_\theta \odot (w - \bar{w}\mathbf{1}).
     $$
   - Đánh giá chuẩn $\ell_1$: $\|e_{a_t^*} - \pi_\theta\|_1 = 2(1 - p_t)$. Mặt khác, vì $w(u) \in [0, 1]$ nên $\bar{w} \in [p_t w(a_t^*),\, p_t w(a_t^*) + (1 - p_t)]$, do đó $|w(a_t^*) - \bar{w}| \le 1 - p_t$ và:
     $$
     \|\pi_\theta \odot (w - \bar{w}\mathbf{1})\|_1 = p_t |w(a_t^*) - \bar{w}| + \sum_{v \neq a_t^*} \pi_\theta(v)|w(v) - \bar{w}| \le p_t(1 - p_t) + (1 - p_t) \le 2(1 - p_t).
     $$
     Cộng hai vế thu được $\|\nabla_{z_\theta} \ell_{\beta, \kappa}\|_1 \le 2w(a_t^*)(1 - p_t) + 2(1 - p_t) \to 0$ khi $p_t \to 1$.

2. **Hessian & Uniform Smoothness:**
   - Với $f_+$, lấy đạo hàm lần hai theo $z_\theta$:
     $$
     \nabla^2_z f_+ = \beta w(a_t^*)\big(1 - w(a_t^*)\big)(e_{a_t^*} - \pi_\theta)(e_{a_t^*} - \pi_\theta)^\top + w(a_t^*)\big(\text{Diag}(\pi_\theta) - \pi_\theta\pi_\theta^\top\big) \succeq 0.
     $$
     Dùng $w(1 - w) \le \frac{1}{4}$, $\|e_{a_t^*} - \pi_\theta\|_2^2 \le 2$, và định lý vòng tròn Gershgorin $\lambda_{\max}(\text{Diag}(\pi_\theta) - \pi_\theta\pi_\theta^\top) \le \max_v 2\pi_\theta(v)(1 - \pi_\theta(v)) \le \frac{1}{2}$, ta có:
     $$
     0 \;\preceq\; \nabla^2_z f_+ \;\preceq\; \left(\frac{\beta}{2} + \frac{1}{2}\right) I = \frac{1 + \beta}{2} I.
     $$
   - Với $f_-$, xét đạo hàm theo hướng bất kỳ $u \in \mathbb{R}^{|\mathcal{V}|}$. Đặt $\tilde{u}_v := u_v - \mathbb{E}_{\pi_\theta}[u]$, ta có $D_u f_-(z) = \sum_v \pi_\theta(v) w(v) \tilde{u}_v$, đồng thời $D_u \pi_\theta(v) = \pi_\theta(v)\tilde{u}_v$, $D_u w(v) = -\beta w(v)(1 - w(v))\tilde{u}_v$, và $D_u \tilde{u}_v = -\text{Var}_{\pi_\theta}(u) = -\sum_k \pi_\theta(k)\tilde{u}_k^2$. Lấy đạo hàm hướng lần hai:
     $$
     \begin{aligned}
     u^\top \nabla^2_z f_- \, u
     &= \sum_{v \in \mathcal{V}} \Big[ (D_u \pi_\theta(v)) w(v) \tilde{u}_v + \pi_\theta(v) (D_u w(v)) \tilde{u}_v + \pi_\theta(v) w(v) (D_u \tilde{u}_v) \Big] \\
     &= \sum_{v \in \mathcal{V}} \pi_\theta(v) \Big[ w(v)\big(1 - \beta(1 - w(v))\big) - \bar{w} \Big] \tilde{u}_v^2.
     \end{aligned}
     $$
     Với mọi $\beta \in (0, 1]$ và $w(v) \in (0, 1)$, ta có $w(v)(1 - \beta(1 - w(v))) \in (0, 1)$ và $\bar{w} \in (0, 1)$, suy ra trị tuyệt đối của biểu thức trong ngoặc vuông nhỏ hơn $1$. Do đó:
     $$
     \big|u^\top \nabla^2_z f_- \, u\big| \le \sum_{v \in \mathcal{V}} \pi_\theta(v)\tilde{u}_v^2 = \text{Var}_{\pi_\theta}(u) \le \frac{1}{2}\|u\|_2^2 \implies -\frac{1}{2} I \;\preceq\; \nabla^2_z f_- \;\preceq\; \frac{1}{2} I.
     $$
   - Cộng hai bất đẳng thức ma trận của $f_+$ và $f_-$ thu được $-\frac{1}{2} I \preceq \nabla^2_z \ell_{\beta, \kappa}(z_\theta) \preceq \left(1 + \frac{\beta}{2}\right) I$. $\square$

---

### Định lý 3 (Direction-Selective Flatness & OOD Curvature Suppression)
Tại nghiệm tối ưu $\theta^*$ thỏa $\pi_{\theta^*}(\cdot \mid s_t) = \pi_E(\cdot \mid s_t)$, ma trận Hessian theo tham số mô hình $\theta$ của $\mathcal{L}_{\beta, \kappa}(\theta; s_t) := \mathbb{E}_{a \sim \pi_E(\cdot \mid s_t)}[\ell_{\beta, \kappa}(\theta; s_t, a)]$ là:
$$
0 \;\preceq\; \nabla^2_\theta \mathcal{L}_{\beta, \kappa}(\theta^*; s_t) = \mathbb{E}_{a \sim \pi_E(\cdot \mid s_t)} \!\left[ w_{\beta, \kappa}^*(a)\, \nabla_\theta \log \pi_\theta(a \mid s_t)\,\nabla_\theta \log \pi_\theta(a \mid s_t)^\top \right] \;\preceq\; \nabla^2_\theta \mathcal{L}_{\text{SFT}}(\theta^*; s_t),
$$
trong đó $w_{\beta, \kappa}^*(a) := \frac{\kappa}{\kappa + r_{\text{data}}(a \mid s_t)^\beta} \in (0, 1)$.

Hơn nữa, sự giảm độ cong này mang tính **dị hướng (direction-selective)** chứ không phải phép thu phóng hằng số $c \cdot \mathcal{L}_{\text{SFT}}$: tỷ số độ cong tương đối giữa phương OOD ($r_{\text{OOD}} \gg 1$) và phương In-Distribution ($r_{\text{ID}} \approx 1$) là:
$$
\frac{w_{\beta, \kappa}^*(a_{\text{OOD}})}{w_{\beta, \kappa}^*(a_{\text{ID}})} = \frac{\kappa + r_{\text{ID}}^\beta}{\kappa + r_{\text{OOD}}^\beta} \ll 1.
$$

**Chứng minh.**
Tại $\theta^*$ thỏa $r_{\theta^*}(a) = r_{\text{data}}(a)$, các số hạng chứa đạo hàm bậc hai $\nabla^2_\theta \pi_\theta$ triệt tiêu vì hệ số nhân $r_{\text{data}}(a) - r_{\theta^*}(a) = 0$. Do đó, bằng quy tắc dây chuyền cho $D_{h_{\beta, \kappa}}(r_{\text{data}} \| r_\theta)$:
$$
\begin{aligned}
\nabla^2_\theta \mathcal{L}_{\beta, \kappa}(\theta^*; s_t)
&= \sum_{a \in \mathcal{V}} \pi_{\text{ref}}(a \mid s_t)\, h''_{\beta, \kappa}(r_{\text{data}}(a))\, \nabla_\theta r_\theta(a)\,\nabla_\theta r_\theta(a)^\top \Big|_{\theta = \theta^*} \\
&= \sum_{a \in \mathcal{V}} \pi_E(a \mid s_t)\, \big[r_{\text{data}}(a) h''_{\beta, \kappa}(r_{\text{data}}(a))\big]\, \nabla_\theta \log \pi_\theta(a)\,\nabla_\theta \log \pi_\theta(a)^\top \Big|_{\theta = \theta^*} \\
&= \mathbb{E}_{a \sim \pi_E(\cdot \mid s_t)} \!\left[ w_{\beta, \kappa}^*(a)\, \nabla_\theta \log \pi_\theta(a \mid s_t)\,\nabla_\theta \log \pi_\theta(a \mid s_t)^\top \right].
\end{aligned}
$$
Vì $0 < w_{\beta, \kappa}^*(a) < 1$ và $\nabla^2_\theta \mathcal{L}_{\text{SFT}}(\theta^*; s_t) = \mathbb{E}_{a \sim \pi_E}[\nabla_\theta \log \pi_\theta(a)\,\nabla_\theta \log \pi_\theta(a)^\top]$ (ma trận Fisher), ta có $0 \preceq \nabla^2_\theta \mathcal{L}_{\beta, \kappa}(\theta^*; s_t) \preceq \nabla^2_\theta \mathcal{L}_{\text{SFT}}(\theta^*; s_t)$ (chặt trên không gian con có $\nabla_\theta \pi_\theta \neq 0$). Việc chọn $\beta \in (0, 1)$ nén độ cong chọn lọc theo $r_{\text{OOD}}^{-\beta}$ trên các hướng lệch mạnh khỏi $\pi_{\text{ref}}$ (giảm quá khớp OOD) trong khi vẫn tránh triệt tiêu gradient sớm khi học token suy luận mới. $\square$

---

### Định lý 4 (Two-Sided Trajectory Sandwich & Tight $O(T)$ MDP Exposure-Bias Bound)
Đặt $M(\theta) := \sup_{s, a} \max\!\big(r_{\text{data}}(a \mid s),\, r_\theta(a \mid s)\big) < \infty$ (hữu hạn trên LLM softmax với từ vựng hữu hạn). Khi đó với mọi $\beta \in (0, 1]$ và $\kappa > 0$:
1. **Bất đẳng thức kẹp hai chiều ở mức toàn chuỗi (Trajectory Sandwich):**
   $$
   \frac{\kappa}{\kappa + M(\theta)^\beta}\, D_{\text{KL}}\!\big(\pi_E(y \mid x) \,\|\, \pi_\theta(y \mid x)\big)
   \;\le\; \mathcal{L}_{\beta, \kappa}^{\text{sum}}(\theta) - \mathcal{L}_{\beta, \kappa}^{\text{sum}}(\theta^*)
   \;\le\; D_{\text{KL}}\!\big(\pi_E(y \mid x) \,\|\, \pi_\theta(y \mid x)\big).
   $$
2. **Chặn trên $O(T)$ cho sai số thực thi toàn chuỗi khi rollout tự hồi quy:** Với mọi hàm thưởng bước bị chặn $|R(s_t, a_t)| \le R_{\max}$ và tổng phần thưởng kỳ vọng toàn chuỗi $J(\pi) := \mathbb{E}_{y \sim \pi(\cdot \mid x)}\!\left[\sum_{t=1}^T R(s_t, y_t)\right]$:
   $$
   J(\pi_E) - J(\pi_\theta)
   \;\le\; 2 R_{\max} T \, D_{\text{TV}}\!\big(\pi_E(y \mid x),\, \pi_\theta(y \mid x)\big)
   \;\le\; R_{\max} T \sqrt{\frac{2\big(\kappa + M(\theta)^\beta\big)}{\kappa}\,\Big(\mathcal{L}_{\beta, \kappa}^{\text{sum}}(\theta) - \mathcal{L}_{\beta, \kappa}^{\text{sum}}(\theta^*)\Big)}.
   $$

**Chứng minh.**
1. Trên đoạn $u \in (0, M(\theta)]$, ta có:
   $$
   \frac{\kappa}{\kappa + M(\theta)^\beta}\,\frac{1}{u} \;\le\; h''_{\beta, \kappa}(u) = \frac{\kappa}{u(\kappa + u^\beta)} \;\le\; \frac{1}{u}.
   $$
   Sử dụng biểu diễn tích phân của phân kỳ Bregman $B_h(r_1 \| r_2) = \int_{r_2}^{r_1} (r_1 - u) h''(u)\,du$ (với $(r_1 - u)\,du \ge 0$ trên toàn đoạn tích phân) và lưu ý $h_{\text{KL}}''(u) = \frac{1}{u}$ sinh ra $D_{\text{KL}}$:
   $$
   \frac{\kappa}{\kappa + M(\theta)^\beta}\, D_{\text{KL}}\!\big(\pi_E(\cdot \mid s_t) \,\|\, \pi_\theta(\cdot \mid s_t)\big)
   \;\le\; D_{h_{\beta, \kappa}}\!\big(r_{\text{data}}(\cdot \mid s_t) \,\|\, r_\theta(\cdot \mid s_t)\big)
   \;\le\; D_{\text{KL}}\!\big(\pi_E(\cdot \mid s_t) \,\|\, \pi_\theta(\cdot \mid s_t)\big).
   $$
   Lấy kỳ vọng theo quỹ đạo $y \sim \pi_E(\cdot \mid x)$, cộng dồn từ $t=1$ đến $T$ và áp dụng quy tắc dây chuyền của KL $\sum_{t=1}^T \mathbb{E}_{y_{<t} \sim \pi_E}[D_{\text{KL}}(\pi_E(\cdot \mid s_t) \| \pi_\theta(\cdot \mid s_t))] = D_{\text{KL}}(\pi_E(y \mid x) \| \pi_\theta(y \mid x))$ ta thu được (1).
2. Vì $\left|\sum_{t=1}^T R(s_t, y_t)\right| \le R_{\max} T$ với mọi quỹ đạo $y$, theo định nghĩa khoảng cách biến phân toàn phần $D_{\text{TV}}$ và bất đẳng thức Pinsker trực tiếp ở mức phân phối quỹ đạo $D_{\text{TV}}(\pi_E, \pi_\theta) \le \sqrt{\frac{1}{2} D_{\text{KL}}(\pi_E \| \pi_\theta)}$:
   $$
   J(\pi_E) - J(\pi_\theta) \le 2 R_{\max} T \, D_{\text{TV}}\!\big(\pi_E(y \mid x),\, \pi_\theta(y \mid x)\big) \le R_{\max} T \sqrt{2 D_{\text{KL}}\!\big(\pi_E(y \mid x) \,\|\, \pi_\theta(y \mid x)\big)}.
   $$
   Thay chặn trên của $D_{\text{KL}}$ từ phần (1) hoàn tất chứng minh. Hệ số $\frac{\kappa + M(\theta)^\beta}{\kappa}$ cho thấy chọn $\beta < 1$ giúp làm chặt cận hội tụ MDP mạnh hơn hẳn so với $\beta = 1$ khi $M(\theta)$ lớn. $\square$

---

### Định lý 5 (Scale-Invariant Generalization Advantage of $\beta$-BPFT over Standard SFT)

#### Thiết lập & Chế độ áp dụng (Contiguous Huber Shift Model)
> [!NOTE]
> **Trung thực với định lý Cramér–Rao & Chế độ thắng chặt:**
> Tại chế độ hoàn toàn realizable, không nhiễu/dịch chuyển ($\tau = 0$), SFT (MLE) đạt cận dưới phương sai tiệm cận Cramér–Rao. Ngoài ra, $\beta$-BPFT **không** triệt tiêu mọi dạng *random label noise* trên cùng miền $P_{\text{core}}$ (vì nhãn sai có $r_{\theta^*}(a \mid s) \le 1 \Rightarrow w^*(a; s)$ không nhỏ). Lợi thế tổng quát hóa thực sự của $\beta$-BPFT nằm ở chế độ **High-Shift Auxiliary / OOD Domain Contamination** — nơi tập huấn luyện chứa một tỷ lệ nhỏ các mẫu phụ dịch chuyển mạnh khỏi $\pi_{\text{ref}}$, trong khi cả hai phương pháp được đánh giá trên **cùng một thước đo chung (common test metric)**.

Xét họ tham số trơn $\{\pi_\theta\}_{\theta \in \Theta}$ ($\Theta \subset \mathbb{R}^d$) thỏa các điều kiện chính quy chuẩn của M-estimation (van der Vaart, 1998: tính nhất quán trên $\text{int}(\Theta)$, $\pi_\theta$ khả vi bậc 3 bị chặn địa phương quanh $\theta^*$, ma trận thông tin Fisher khả nghịch $\mathcal{I}(\theta^*) := \mathbb{E}_{P_{\text{core}}}[g(s, a) g(s, a)^\top] \succ 0$ với $g(s, a) := \nabla_\theta \log \pi_{\theta^*}(a \mid s)$).

Tập huấn luyện gồm $n$ mẫu i.i.d. rút từ phân phối hỗn hợp contiguous:
$$
P_{\varepsilon_n} = (1 - \varepsilon_n) P_{\text{core}} + \varepsilon_n P_{\text{shift}}, \qquad \varepsilon_n = \sqrt{\frac{\tau}{n}} \;\; (\tau \ge 0).
$$
- Trên miền đánh giá cốt lõi $P_{\text{core}}$, chuyên gia realizable tại $\theta^* \in \text{int}(\Theta)$ ($\pi_E(\cdot \mid s) = \pi_{\theta^*}(\cdot \mid s)$) với các biên tỷ số mật độ:
  $$
  r_{\min}^{\text{core}} := \inf_{(s, a) \in \text{supp}(P_{\text{core}})} r_{\theta^*}(a \mid s) \ge 0, \qquad
  r_{\text{core}} := \sup_{(s, a) \in \text{supp}(P_{\text{core}})} r_{\theta^*}(a \mid s) < \infty,
  $$
  kéo theo trên $P_{\text{core}}$, trọng số $w^*(a; s) := \frac{\kappa}{\kappa + r_{\theta^*}(a \mid s)^\beta}$ thỏa:
  $$
  w_{\min}^{\text{core}} := \frac{\kappa}{\kappa + r_{\text{core}}^\beta} \;\le\; w^*(a; s) \;\le\; w_{\max}^{\text{core}} := \frac{\kappa}{\kappa + (r_{\min}^{\text{core}})^\beta} \;\le\; 1.
  $$
- **Thước đo đánh giá chung** cho cả $\hat\theta_n^{\text{SFT}}$ và $\hat\theta_n^{\beta\text{-BPFT}}$ là **Excess Test KL Risk trên $P_{\text{core}}$**:
  $$
  \mathcal{R}_{\text{core}}(\theta) := \mathbb{E}_{s \sim P_{\text{core}}} \!\left[ D_{\text{KL}}\!\big(\pi_{\theta^*}(\cdot \mid s) \,\|\, \pi_\theta(\cdot \mid s)\big) \right].
  $$
- **Định nghĩa rủi ro tiệm cận chuẩn Le Cam–Huber:** Với $Z := \lim_{n \to \infty}^{(d)} \sqrt{n}(\hat\theta_n - \theta^*)$, định nghĩa:
  $$
  \mathcal{R}_{\text{asym}}(\hat\theta; \tau) := \frac{1}{2}\,\mathbb{E}\!\left[Z^\top \mathcal{I}(\theta^*) Z\right].
  $$
  *(Khi dãy $n\,\mathcal{R}_{\text{core}}(\hat\theta_n)$ khả tích đồng đều — uniform integrability — thì $\mathcal{R}_{\text{asym}}(\hat\theta; \tau) = \lim_{n \to \infty} n\,\mathbb{E}[\mathcal{R}_{\text{core}}(\hat\theta_n)]$.)*

Ký hiệu chuẩn Mahalanobis theo Fisher $\|v\|_{\mathcal{I}^{-1}} := \sqrt{v^\top \mathcal{I}(\theta^*)^{-1} v}$, hàm điểm (score) của SFT và $\beta$-BPFT:
$$
\psi_{\text{SFT}}(\theta; s, a) = -g_\theta(s, a), \qquad
\psi_{\beta, \kappa}(\theta; s, a) = -w(a; s) g_\theta(s, a) + \mathbb{E}_{v \sim \pi_\theta(\cdot \mid s)}\big[w(v; s) g_\theta(s, v)\big].
$$
Đặt $H_{\beta, \kappa} := \mathbb{E}_{P_{\text{core}}}[w^*(a; s) g(s, a) g(s, a)^\top]$, $\Sigma_{\beta, \kappa} := \mathbb{E}_{P_{\text{core}}}[\psi_{\beta, \kappa}(\theta^*) \psi_{\beta, \kappa}(\theta^*)^\top]$, $b_{\text{SFT}} := \mathbb{E}_{P_{\text{shift}}}[-g(s, a)] \neq 0$, $b_{\beta, \kappa} := \mathbb{E}_{P_{\text{shift}}}[\psi_{\beta, \kappa}(\theta^*; s, a)]$, và **hệ số suy giảm lệch bất biến theo thang đo**:
$$
\delta_{\text{shift}} := \frac{\|b_{\beta, \kappa}\|_{\mathcal{I}^{-1}}}{\|b_{\text{SFT}}\|_{\mathcal{I}^{-1}}}.
$$

#### Phát biểu Định lý 5
Với mọi $\beta \in (0, 1]$ và $\kappa > 0$:

1. **Biểu thức chính xác & Bất biến hoàn toàn theo thang đo (Scale-Invariance):**
   $$
   \mathcal{R}_{\text{asym}}(\hat\theta^{\text{SFT}}; \tau) = \frac{d}{2} + \frac{\tau}{2}\|b_{\text{SFT}}\|_{\mathcal{I}^{-1}}^2,
   $$
   $$
   \mathcal{R}_{\text{asym}}(\hat\theta^{\beta\text{-BPFT}}; \tau) = \frac{1}{2}\,\text{tr}\!\big(H_{\beta, \kappa}^{-1}\mathcal{I}(\theta^*) H_{\beta, \kappa}^{-1}\Sigma_{\beta, \kappa}\big) + \frac{\tau}{2}\, b_{\beta, \kappa}^\top H_{\beta, \kappa}^{-1}\mathcal{I}(\theta^*) H_{\beta, \kappa}^{-1} b_{\beta, \kappa}.
   $$
   Mọi số hạng đều bất biến $100\%$ khi nhân $\ell_{\beta, \kappa} \mapsto c\,\ell_{\beta, \kappa}$ ($c > 0$), triệt tiêu hoàn toàn *Scale-Invariance Trap*.

2. **Cận trên chặt của Variance (hữu hạn ngay cả khi $\kappa \to 0^+$):**
   $$
   \frac{d}{2} \;\le\; \mathcal{R}_{\text{asym}}(\hat\theta^{\beta\text{-BPFT}}; 0) \;\le\; \frac{w_{\max}^{\text{core}}}{w_{\min}^{\text{core}}}\,\frac{d}{2} = \frac{\kappa + r_{\text{core}}^\beta}{\kappa + (r_{\min}^{\text{core}})^\beta}\,\frac{d}{2}.
   $$

3. **Lợi thế tổng quát hóa chặt, Ngưỡng chuyển pha $\tau^*$ & Cận $O(w_{\text{shift}}^{\text{eff}})$:**
   $$
   \mathcal{R}_{\text{asym}}(\hat\theta^{\beta\text{-BPFT}}; \tau) \;\le\; \frac{\kappa + r_{\text{core}}^\beta}{\kappa + (r_{\min}^{\text{core}})^\beta}\,\frac{d}{2} + \frac{\tau}{2}\left(\frac{\kappa + r_{\text{core}}^\beta}{\kappa}\right)^2 \delta_{\text{shift}}^2\,\|b_{\text{SFT}}\|_{\mathcal{I}^{-1}}^2.
   $$
   Bất cứ khi nào $\delta_{\text{shift}} < \frac{\kappa}{\kappa + r_{\text{core}}^\beta}$, ta có **lợi thế tổng quát hóa chặt** $\mathcal{R}_{\text{asym}}(\hat\theta^{\beta\text{-BPFT}}; \tau) < \mathcal{R}_{\text{asym}}(\hat\theta^{\text{SFT}}; \tau)$ với mọi:
   $$
   \tau \;>\; \tau^* := \frac{d \cdot \dfrac{r_{\text{core}}^\beta - (r_{\min}^{\text{core}})^\beta}{\kappa + (r_{\min}^{\text{core}})^\beta}}{\|b_{\text{SFT}}\|_{\mathcal{I}^{-1}}^2 \left[1 - \left(\dfrac{\kappa + r_{\text{core}}^\beta}{\kappa}\right)^2 \delta_{\text{shift}}^2\right]}.
   $$
   Hơn nữa, định nghĩa trọng số hiệu dụng trên $P_{\text{shift}}$ bằng $L_2$-moment:
   $$
   w_{\text{shift}}^{\max} := \sup_{(s, a) \in \text{supp}(P_{\text{shift}})} w^*(a; s), \qquad
   w_{\text{shift}}^{(2)} := \sup_{s \in \text{supp}(P_{\text{shift}})} \sqrt{\mathbb{E}_{v \sim \pi_{\theta^*}(\cdot \mid s)}\!\left[w^*(v; s)^2\right]}, \qquad
   w_{\text{shift}}^{\text{eff}} := \max\!\big(w_{\text{shift}}^{\max},\, w_{\text{shift}}^{(2)}\big),
   $$
   thì:
   $$
   \delta_{\text{shift}} \;\le\; w_{\text{shift}}^{\text{eff}} \cdot \rho_{\text{shift}}, \qquad
   \rho_{\text{shift}} := \frac{\mathbb{E}_{P_{\text{shift}}}[\|g(s, a)\|_{\mathcal{I}^{-1}}] + \mathbb{E}_{s \sim P_{\text{shift}}}\!\left[\sqrt{\mathbb{E}_{v \sim \pi_{\theta^*}(\cdot \mid s)}[\|g(s, v)\|_{\mathcal{I}^{-1}}^2]}\right]}{\|\mathbb{E}_{P_{\text{shift}}}[g(s, a)]\|_{\mathcal{I}^{-1}}}.
   $$

#### Hệ quả 5.1 (Non-Vacuousness trên LLM Softmax)
Xét phân phối $P_{\text{shift}}$ trên LLM softmax ($\pi_{\theta^*}(v \mid s) > 0, \forall v \in \mathcal{V}$), trong đó tại mỗi prefix $s \in \text{supp}(P_{\text{shift}})$, tồn tại tập hành động chuyên biệt $A_s \subset \mathcal{V}$ sao cho:
1. Mọi hành động quan sát $a \in \text{supp}(P_{\text{shift}}(\cdot \mid s))$ nằm trong $A_s$ và $r_{\theta^*}(v \mid s) \ge R_{\text{shift}}$ với mọi $v \in A_s$;
2. Phần đuôi xác suất ngoài $A_s$ là $\eta := \sup_{s \in \text{supp}(P_{\text{shift}})} \pi_{\theta^*}(A_s^c \mid s) \in [0, 1)$.

Khi đó $w_{\text{shift}}^{\max} \le \frac{\kappa}{\kappa + R_{\text{shift}}^\beta}$ và $w_{\text{shift}}^{(2)} \le \sqrt{\left(\frac{\kappa}{\kappa + R_{\text{shift}}^\beta}\right)^2 + \eta} \le \frac{\kappa}{\kappa + R_{\text{shift}}^\beta} + \sqrt{\eta}$, nên điều kiện thắng chặt $\left(\frac{\kappa + r_{\text{core}}^\beta}{\kappa}\right)\delta_{\text{shift}} < 1$ được đảm bảo bất cứ khi nào:
$$
\rho_{\text{shift}} \left(\frac{\kappa + r_{\text{core}}^\beta}{\kappa + R_{\text{shift}}^\beta} + \frac{\kappa + r_{\text{core}}^\beta}{\kappa}\sqrt{\eta}\right) \;<\; 1.
$$
Đặc biệt, khi phần đuôi đủ nhỏ $\eta \le \left(\frac{\kappa}{\kappa + R_{\text{shift}}^\beta}\right)^2$ (hoặc $\eta = 0$), điều kiện rút gọn thành:
$$
R_{\text{shift}}^\beta \;>\; 2\rho_{\text{shift}}\big(\kappa + r_{\text{core}}^\beta\big) - \kappa,
$$
chứng tỏ tập các bài toán mà $\beta$-BPFT thắng chặt SFT trên cùng thước đo Test KL Risk là **không rỗng, đạt đúng bậc $O(R_{\text{shift}}^{-\beta})$, và hoàn toàn tương thích với LLM softmax**.

**Chứng minh Định lý 5 & Hệ quả 5.1.**
1. **Phần (1):** Dưới các điều kiện chính quy chuẩn của M-estimation với nhiễu loạn contiguous $P_{\varepsilon_n}$ ($\varepsilon_n = \sqrt{\tau / n}$), định lý Local Asymptotic Normality cho:
   $$
   \sqrt{n}(\hat\theta_n - \theta^*) \xrightarrow{d} Z \sim \mathcal{N}\!\big(-\sqrt{\tau}\, H^{-1} b,\; H^{-1} \Sigma H^{-1}\big).
   $$
   Tính trực tiếp $\frac{1}{2}\mathbb{E}[Z^\top \mathcal{I}(\theta^*) Z] = \frac{1}{2}\text{tr}(H^{-1}\mathcal{I}H^{-1}\Sigma) + \frac{\tau}{2} b^\top H^{-1}\mathcal{I}H^{-1} b$. Với SFT, $H = \Sigma = \mathcal{I}(\theta^*)$ nên cho $\frac{d}{2} + \frac{\tau}{2}\|b_{\text{SFT}}\|_{\mathcal{I}^{-1}}^2$. Khi nhân $\ell_{\beta, \kappa} \mapsto c\,\ell_{\beta, \kappa}$ ($c > 0$), bộ ba $(H, \Sigma, b) \mapsto (cH, c^2\Sigma, cb)$ nên mọi hệ số $c$ tự triệt tiêu hoàn toàn.
2. **Phần (2):** Vế trái là hệ quả trực tiếp của cận dưới Cramér–Rao ($H^{-1}\Sigma H^{-1} \succeq \mathcal{I}^{-1}$). Với vế phải, cố định $s$ và đặt $X := w^*(a; s) g(s, a)$ với $a \sim \pi_{\theta^*}(\cdot \mid s)$; khi đó $\psi_{\beta, \kappa}(\theta^*; s, a) = -(X - \mathbb{E}[X \mid s])$. Vì $w^*(a; s) \le w_{\max}^{\text{core}}$ trên $P_{\text{core}}$:
   $$
   \Sigma_{\beta, \kappa} = \mathbb{E}_{s \sim P_{\text{core}}}[\text{Cov}(X \mid s)] \;\preceq\; \mathbb{E}_{P_{\text{core}}}\!\big[w^*(a; s)^2 g g^\top\big] \;\preceq\; w_{\max}^{\text{core}}\, \mathbb{E}_{P_{\text{core}}}\!\big[w^*(a; s) g g^\top\big] = w_{\max}^{\text{core}}\, H_{\beta, \kappa}.
   $$
   Suy ra $H_{\beta, \kappa}^{-1/2} \Sigma_{\beta, \kappa} H_{\beta, \kappa}^{-1/2} \preceq w_{\max}^{\text{core}} I$, kéo theo $\text{tr}(H_{\beta, \kappa}^{-1}\mathcal{I} H_{\beta, \kappa}^{-1}\Sigma_{\beta, \kappa}) \le w_{\max}^{\text{core}}\,\text{tr}(H_{\beta, \kappa}^{-1}\mathcal{I})$. Mặt khác $H_{\beta, \kappa} \succeq w_{\min}^{\text{core}}\,\mathcal{I}(\theta^*) \succ 0 \implies \text{tr}(H_{\beta, \kappa}^{-1}\mathcal{I}) \le d / w_{\min}^{\text{core}}$, hoàn tất (2).
3. **Phần (3) & Hệ quả 5.1:** Từ $\mathcal{I}^{-1/2} H_{\beta, \kappa} \mathcal{I}^{-1/2} \succeq w_{\min}^{\text{core}} I \succ 0$, mọi giá trị riêng của $(\mathcal{I}^{-1/2} H_{\beta, \kappa} \mathcal{I}^{-1/2})^{-2}$ đều $\le (w_{\min}^{\text{core}})^{-2}$, suy ra:
   $$
   H_{\beta, \kappa}^{-1}\mathcal{I}(\theta^*) H_{\beta, \kappa}^{-1} \;\preceq\; \frac{1}{(w_{\min}^{\text{core}})^2}\,\mathcal{I}(\theta^*)^{-1} = \left(\frac{\kappa + r_{\text{core}}^\beta}{\kappa}\right)^2 \mathcal{I}(\theta^*)^{-1}.
   $$
   Nhân hai vế với $b_{\beta, \kappa}$, cộng với cận phần (2), rồi giải bất phương trình $\text{cận trên } \beta\text{-BPFT} < \frac{d}{2} + \frac{\tau}{2}\|b_{\text{SFT}}\|_{\mathcal{I}^{-1}}^2$ thu được ngay ngưỡng $\tau^*$. Với cận $\delta_{\text{shift}}$, áp dụng bất đẳng thức tam giác, Jensen cho chuẩn $\|\cdot\|_{\mathcal{I}^{-1}}$, và bất đẳng thức Cauchy–Schwarz trực tiếp cho kỳ vọng theo $v \sim \pi_{\theta^*}(\cdot \mid s)$:
   $$
   \big\|\mathbb{E}_{v \sim \pi_{\theta^*}(\cdot \mid s)}[w^*(v; s) g(s, v)]\big\|_{\mathcal{I}^{-1}} \le \sqrt{\mathbb{E}_{\pi_{\theta^*}}[w^*(v; s)^2]}\,\sqrt{\mathbb{E}_{\pi_{\theta^*}}[\|g(s, v)\|_{\mathcal{I}^{-1}}^2]} \le w_{\text{shift}}^{(2)}\sqrt{\mathbb{E}_{\pi_{\theta^*}}[\|g(s, v)\|_{\mathcal{I}^{-1}}^2]}.
   $$
   Cuối cùng, với Hệ quả 5.1, tách kỳ vọng $\mathbb{E}_{\pi_{\theta^*}}[w^*(v; s)^2] = \mathbb{E}[w^2 \mathbf{1}_{A_s}] + \mathbb{E}[w^2 \mathbf{1}_{A_s^c}] \le \left(\frac{\kappa}{\kappa + R_{\text{shift}}^\beta}\right)^2 + \eta$ và dùng $\sqrt{x^2 + \eta} \le x + \sqrt{\eta}$ hoàn tất chứng minh. $\square$

---

## 4. Triển khai thực tế an toàn số học (Tiêu chuẩn $\beta = 1/2$)

### 4.1. Công thức không `NaN` ở cả Forward và Backward Pass
Đặt $\ell_v := \log \pi_\theta(v \mid s_t)$ và $\ell_v^{\text{ref}} := \log \pi_{\text{ref}}(v \mid s_t)$ tính trực tiếp từ `F.log_softmax` (luôn hữu hạn trên logits hữu hạn; tuyệt đối không gọi `sqrt(p)` để tránh đạo hàm $1/\sqrt{0} = \infty$ ở backward pass):

- **Số hạng dương (+):**
  $$
  f_+(\theta; s_t, a_t^*) = 2\,\text{softplus}\!\left(\frac{1}{2}\big(\ell_{a_t^*}^{\text{ref}} - \ell_{a_t^*}\big) + \log \kappa\right).
  $$
- **Số hạng âm (-):**
  $$
  f_-(\theta; s_t) = 2 \sum_{v \in \mathcal{V}} \left[ \kappa \exp\!\left(\frac{\ell_v + \ell_v^{\text{ref}}}{2}\right) - \kappa^2 \exp(\ell_v^{\text{ref}}) \cdot \text{softplus}\!\left(\frac{\ell_v - \ell_v^{\text{ref}}}{2} - \log \kappa\right) \right].
  $$

> [!IMPORTANT]
> **Lưu ý chống *catastrophic cancellation* trong `bf16`:**
> Số hạng $f_-$ có cấu trúc dạng $x - \log(1 + x)$ với $x = \sqrt{r_\theta}/\kappa$. Khi $x \ll 1$, nên thực hiện phép tính `log_softmax` và tổng reduction của $f_-$ ở **`fp32`** (chuẩn của PyTorch AMP / chunked vocab loss) để tránh mất độ chính xác số học.

### 4.2. Mã PyTorch minh họa (1 forward pass teacher-forcing)

```python
import math
import torch
import torch.nn.functional as F

def beta_bpft_loss_sqrt(
    logits_theta: torch.Tensor,   # [B, T, V]
    logits_ref: torch.Tensor,     # [B, T, V] (detached / no_grad)
    target_ids: torch.Tensor,     # [B, T]
    kappa: float = 1.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Square-Root Tempered BPFT (beta = 1/2), exact & fp32-safe."""
    mask = target_ids != ignore_index
    valid_targets = target_ids.clamp_min(0)

    # Tính log-probs ở fp32 để tránh catastrophic cancellation trong bf16
    log_p = F.log_softmax(logits_theta.float(), dim=-1)
    with torch.no_grad():
        log_p_ref = F.log_softmax(logits_ref.float(), dim=-1)

    log_kappa = math.log(kappa)

    # Term (+): trên token chuyên gia a_t^*
    log_pt = log_p.gather(-1, valid_targets.unsqueeze(-1)).squeeze(-1)
    log_pt_ref = log_p_ref.gather(-1, valid_targets.unsqueeze(-1)).squeeze(-1)
    term_pos = 2.0 * F.softplus(0.5 * (log_pt_ref - log_pt) + log_kappa)

    # Term (-): kỳ vọng chính xác trên pi_ref (có thể chunk theo T để tiết kiệm VRAM)
    term_neg_per_v = (
        kappa * torch.exp(0.5 * (log_p + log_p_ref))
        - (kappa ** 2) * torch.exp(log_p_ref) * F.softplus(0.5 * (log_p - log_p_ref) - log_kappa)
    )
    term_neg = 2.0 * term_neg_per_v.sum(dim=-1)

    loss_per_token = (term_pos + term_neg) * mask.float()
    return loss_per_token.sum() / mask.float().sum().clamp_min(1.0)
```

*(Ghi chú mở rộng: Nếu cần giảm độ phức tạp từ $O(|\mathcal{V}|)$ xuống $O(K)$ với $K \ll |\mathcal{V}|$, ta có thể thay tổng $\sum_{v \in \mathcal{V}} \pi_{\text{ref}}(v \mid s_t)\,\phi_{1/2, \kappa}(r_\theta(v))$ bằng ước lượng **unbiased $K$-sample Monte-Carlo** lấy mẫu $v_1, \dots, v_K \sim \pi_{\text{ref}}(\cdot \mid s_t)$ mà vẫn giữ nguyên tính chất không chệch của gradient và bảo toàn chính xác nghiệm tối ưu $\pi_{\hat\theta} = \pi_E$ ở Định lý 1.)*
