## 3. Handle outliers bằng các phương pháp PCA + IsolationForest

### 3.1. Trị riêng và vector riêng (Eigenvalue and Eigenvector)

Cho một ma trận vuông $A \in \mathbb{R}^{n \times n}$.  
Một **vector riêng** (eigenvector) $\mathbf{v} \neq \mathbf{0}$ và một **trị riêng** (eigenvalue) $\lambda \in \mathbb{R}$ được định nghĩa là cặp thỏa mãn:

$$
A\mathbf{v} = \lambda \mathbf{v}
$$

Trong đó:
- $A$ là ma trận vuông cần xét.  
- $\mathbf{v}$ là vector riêng (eigenvector) tương ứng với trị riêng $\lambda$.  
- $\lambda$ là trị riêng (eigenvalue) của ma trận $A$.

Nói cách khác, khi ma trận $A$ tác động lên vector $\mathbf{v}$, nó **không làm thay đổi hướng** của $\mathbf{v}$ mà chỉ **phóng đại hoặc thu nhỏ** nó theo hệ số $\lambda$.  
Nếu $\lambda > 1$, vector bị phóng đại; nếu $0 < \lambda < 1$, vector bị thu nhỏ; còn nếu $\lambda < 0$, hướng của vector bị đảo ngược.

### 3.2. Cách tìm Trị riêng (Eigenvalues)

Để tìm các trị riêng, chúng ta cần giải phương trình $A\mathbf{v} = \lambda \mathbf{v}$.

1.  Chuyển vế: $A\mathbf{v} - \lambda \mathbf{v} = \mathbf{0}$
2.  Để thực hiện phép trừ, ta nhân $\lambda$ với **ma trận đơn vị $I$**: $A\mathbf{v} - \lambda I \mathbf{v} = \mathbf{0}$
3.  Đặt $\mathbf{v}$ làm nhân tử chung: $(A - \lambda I)\mathbf{v} = \mathbf{0}$

Phương trình này có ý nghĩa rất quan trọng. Nó nói rằng vector riêng $\mathbf{v}$ (là một vector $\neq \mathbf{0}$) nằm trong **không gian rỗng (nullspace)** của ma trận $(A - \lambda I)$.

Một hệ phương trình $(A - \lambda I)\mathbf{v} = \mathbf{0}$ chỉ có nghiệm $\mathbf{v} \neq \mathbf{0}$ khi và chỉ khi ma trận $(A - \lambda I)$ là **ma trận suy biến** (singular), tức là định thức (determinant) của nó phải bằng 0.

> **Phương trình đặc trưng (Characteristic Equation):**
> $$
> \det(A - \lambda I) = 0
> $$

Giải phương trình này (một phương trình đa thức theo $\lambda$) sẽ cho chúng ta tất cả các trị riêng $\lambda$.

### Ví dụ với ma trận 2x2 (Kiến thức THPT)

Chúng ta hãy sử dụng một ma trận 2x2 cơ bản:

$$
A = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}
$$

**Bước 1: Thiết lập $(A - \lambda I)$**

$$
A - \lambda I = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix} - \lambda \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
= \begin{bmatrix} 4 - \lambda & 1 \\ 2 & 3 - \lambda \end{bmatrix}
$$

**Bước 2: Tính $\det(A - \lambda I)$ và cho bằng 0**
Đối với ma trận 2x2 $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$, định thức (theo kiến thức THPT) là $ad - bc$.

$$
\det(A - \lambda I) = (4 - \lambda)(3 - \lambda) - (1)(2) = 0
$$

**Bước 3: Giải phương trình đặc trưng**

$$
(12 - 4\lambda - 3\lambda + \lambda^2) - 2 = 0
$$

$$
\lambda^2 - 7\lambda + 10 = 0
$$

Phân tích thành nhân tử:

$$
(\lambda - 2)(\lambda - 5) = 0
$$

Kết quả là ta có hai trị riêng:
- $\lambda_1 = 2$
- $\lambda_2 = 5$

---

### 3.3. Cách tìm Vector riêng (Eigenvectors)

Với mỗi trị riêng $\lambda$ tìm được, chúng ta thay nó trở lại phương trình $(A - \lambda I)\mathbf{v} = \mathbf{0}$ và giải tìm vector $\mathbf{v} = \begin{bmatrix} x \\ y \end{bmatrix}$.

### Trường hợp 1: $\lambda_1 = 2$

Ta giải phương trình $(A - 2I)\mathbf{v}_1 = \mathbf{0}$:

$$
\begin{bmatrix} 4 - 2 & 1 \\ 2 & 3 - 2 \end{bmatrix}
\begin{bmatrix} x \\ y \end{bmatrix} =
\begin{bmatrix} 0 \\ 0 \end{bmatrix}
\implies
\begin{bmatrix} 2 & 1 \\ 2 & 1 \end{bmatrix}
\begin{bmatrix} x \\ y \end{bmatrix} =
\begin{bmatrix} 0 \\ 0 \end{bmatrix}
$$

Cả hai hàng đều cho cùng một phương trình: $2x + y = 0 \implies y = -2x$.
- Nếu ta chọn $x = 1$, thì $y = -2$. Ta được $\mathbf{v}_1 = \begin{bmatrix} 1 \\ -2 \end{bmatrix}$.

### Trường hợp 2: $\lambda_2 = 5$

Ta giải phương trình $(A - 5I)\mathbf{v}_2 = \mathbf{0}$:

$$
\begin{bmatrix} 4 - 5 & 1 \\ 2 & 3 - 5 \end{bmatrix}
\begin{bmatrix} x \\ y \end{bmatrix} =
\begin{bmatrix} 0 \\ 0 \end{bmatrix}
\implies
\begin{bmatrix} -1 & 1 \\ 2 & -2 \end{bmatrix}
\begin{bmatrix} x \\ y \end{bmatrix} =
\begin{bmatrix} 0 \\ 0 \end{bmatrix}
$$

Cả hai hàng đều cho cùng một phương trình: $-x + y = 0 \implies x = y$.
- Nếu ta chọn $x = 1$, thì $y = 1$. Ta được $\mathbf{v}_2 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$.

---

### 3.4. Ma trận lớn hơn và Phép khai triển Cofactor

Quy trình trên áp dụng cho mọi kích thước ma trận. Điểm khác biệt duy nhất là cách tính định thức.

Đối với ma trận $3 \times 3$ hoặc lớn hơn, bạn không thể dùng `ad-bc`. Bạn phải dùng **phép khai triển cofactor** (Cofactor Expansion) để tính $\det(A - \lambda I)$.

Ví dụ, khai triển theo hàng 1 của ma trận $3 \times 3$ $B$:

$$
\det(B) = b_{11}C_{11} - b_{12}C_{12} + b_{13}C_{13}
$$

Trong đó $C_{ij}$ là định thức của ma trận con (ma trận 2x2) sau khi đã loại bỏ hàng $i$ và cột $j$.

Việc này sẽ tạo ra một phương trình đa thức bậc 3 (cho ma trận 3x3), bậc 4 (cho ma trận 4x4)..., và việc giải phương trình này để tìm $\lambda$ có thể phức tạp.

---

### 3.5. Đặc điểm của $(A - \lambda I)$ và các trường hợp đặc biệt

Ma trận $B = (A - \lambda I)$ là chìa khóa. Việc $\det(B) = 0$ có nghĩa là:
- $B$ **suy biến** (singular).
- Các hàng (và các cột) của $B$ **phụ thuộc tuyến tính** (linearly dependent). Đây là lý do tại sao trong ví dụ 2x2, hai phương trình tìm $x, y$ luôn giống hệt nhau (ví dụ: $2x+y=0$ và $2x+y=0$).
- $B$ có một **không gian rỗng (nullspace)** không tầm thường (chứa nhiều vector hơn là chỉ vector 0). Vector riêng $\mathbf{v}$ chính là một vector (khác 0) bất kỳ trong không gian rỗng đó.

### Bảng các trường hợp đặc biệt

| Loại Ma trận | Đặc điểm | Trị riêng ($\lambda$) | Vector riêng ($\mathbf{v}$) |
| :--- | :--- | :--- | :--- |
| **Ma trận suy biến** | $\det(A) = 0$ | Luôn có ít nhất một $\lambda = 0$ | Vector $\mathbf{v}$ trong không gian rỗng của $A$ (tức là $A\mathbf{v} = 0\mathbf{v}$). |
| **Ma trận chiếu (Projection)** | $P^2 = P$ | Chỉ có thể là $\lambda = 1$ hoặc $\lambda = 0$ | $\mathbf{v}$ (với $\lambda=1$): các vector *nằm trên* không gian chiếu.<br>$\mathbf{v}$ (với $\lambda=0$): các vector *trực giao* với không gian chiếu. |
| **Ma trận đơn vị $I$** | $I\mathbf{v} = \mathbf{v}$ | Chỉ có $\lambda = 1$ (với bội $n$) | **Mọi vector** $\mathbf{v} \neq \mathbf{0}$ đều là vector riêng. |
| **Ma trận tam giác** | Các phần tử bên dưới (hoặc trên) đường chéo chính bằng 0 | Các trị riêng chính là các phần tử **nằm trên đường chéo chính**. | (Phải tính toán, không đơn giản) |

**Ví dụ:**
<p align="center">
  <img src="image-9.jpg" width="400"/>
  <br/>
  <em>Hình 1: Minh họa vector riêng và trị riêng.</em>
</p>

Các ma trận trong ví dụ hình ảnh là một biến thể của ma trận đơn vị, được gọi là **ma trận co giãn** (hoặc ma trận vô hướng), có dạng $k \cdot I$.

### Ví dụ 1: Phóng đại (Expansion)

Xét ma trận:

$$
A = 
\begin{bmatrix}
2 & 0 \\
0 & 2
\end{bmatrix}
$$


Ma trận này có thể được viết là $A = 2 \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = 2I$.

Hãy xem điều gì xảy ra khi nó tác động lên một vector $\mathbf{v} = \begin{bmatrix} x \\ y \end{bmatrix}$ bất kỳ:

$$
A\mathbf{v} = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} 2x \\ 2y \end{bmatrix} = 2 \begin{bmatrix} x \\ y \end{bmatrix} = 2\mathbf{v}
$$

Phương trình $A\mathbf{v} = 2\mathbf{v}$ luôn đúng với **mọi vector $\mathbf{v}$**.
- **Trị riêng (Eigenvalue) là $\lambda = 2$**.
- **Vector riêng (Eigenvector) là tất cả mọi vector** $\mathbf{v} \neq \mathbf{0}$.

Phép biến đổi này chỉ đơn giản là phóng to mọi vector trong không gian lên 2 lần mà không làm thay đổi hướng của bất kỳ vector nào.

### Ví dụ 2: Thu nhỏ (Compression)

Tương tự, xét ma trận $A = \begin{bmatrix} 0.5 & 0 \\ 0 & 0.5 \end{bmatrix}$.

Ma trận này là $A = 0.5 \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = 0.5I$.

Khi tác động lên một vector $\mathbf{v} = \begin{bmatrix} x \\ y \end{bmatrix}$ bất kỳ:

$$
A\mathbf{v} = \begin{bmatrix} 0.5 & 0 \\ 0 & 0.5 \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} 0.5x \\ 0.5y \end{bmatrix} = 0.5 \begin{bmatrix} x \\ y \end{bmatrix} = 0.5\mathbf{v}
$$

Phương trình $A\mathbf{v} = 0.5\mathbf{v}$ cũng luôn đúng với **mọi vector $\mathbf{v}$**.
- **Trị riêng (Eigenvalue) là $\lambda = 0.5$**.
- **Vector riêng (Eigenvector) là tất cả mọi vector** $\mathbf{v} \neq \mathbf{0}$.

Phép biến đổi này thu nhỏ mọi vector lại còn một nửa.

**Kết luận:** Đối với các ma trận có dạng $k \cdot I$ (một hằng số $k$ nhân với ma trận đơn vị $I$), chúng có một trị riêng duy nhất là $\lambda = k$ và **mọi vector (khác 0) trong không gian đều là vector riêng** của chúng.

### 3.6. Phương sai (Variance) và Ma trận Hiệp phương sai (Covariance Matrix)

Trong khi trị riêng (eigenvalues) cho chúng ta biết về *hệ số co giãn*, ma trận hiệp phương sai cho chúng ta biết về *hình dạng* và *hướng* của dữ liệu.

### Phương sai (Variance) là gì?

**Phương sai** (ký hiệu $\sigma^2$ hoặc $\text{Var}(X)$) là một đại lượng đo lường **mức độ phân tán** của một tập hợp dữ liệu (một biến) so với giá trị trung bình của nó.

- **Phương sai nhỏ:** Các điểm dữ liệu có xu hướng tụ tập rất gần giá trị trung bình.
- **Phương sai lớn:** Các điểm dữ liệu trải rộng ra xa giá trị trung bình.

**Công thức (cho mẫu):**
Giả sử ta có một biến $X$ với $n$ điểm dữ liệu $x_1, x_2, \dots, x_n$.
1.  Tính giá trị trung bình (mean) $\mu_x$:
    $$
    \mu_x = \frac{1}{n} \sum_{i=1}^{n} x_i
    $$

2.  Tính phương sai $\text{Var}(X)$:
    $$
    \text{Var}(X) = \sigma_x^2 = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \mu_x)^2
    $$

*(Chúng ta thường chia cho $n-1$ thay vì $n$ để ước lượng phương sai của tổng thể từ dữ liệu mẫu)*.

### Hiệp phương sai (Covariance) là gì?

**Hiệp phương sai** (ký hiệu $\sigma_{xy}$ hoặc $\text{Cov}(X, Y)$) đo lường **mối quan hệ tuyến tính** giữa hai biến $X$ và $Y$. Nó cho biết chúng thay đổi *cùng nhau* như thế nào.

- **$\text{Cov}(X, Y) > 0$ (Dương):** Khi $X$ tăng, $Y$ cũng có xu hướng tăng. Chúng *đồng biến*.
- **$\text{Cov}(X, Y) < 0$ (Âm):** Khi $X$ tăng, $Y$ có xu hướng giảm. Chúng *nghịch biến*.
- **$\text{Cov}(X, Y) \approx 0$ (Bằng 0):** Không có mối quan hệ tuyến tính rõ rệt giữa $X$ và $Y$.

**Công thức (cho mẫu):**
Giả sử ta có $n$ cặp dữ liệu $(x_i, y_i)$.
1.  Tính trung bình $\mu_x$ và $\mu_y$.
2.  Tính hiệp phương sai $\text{Cov}(X, Y)$:
    $$
    \text{Cov}(X, Y) = \sigma_{xy} = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \mu_x)(y_i - \mu_y)
    $$

---

### 3.7. Ma trận Hiệp phương sai (Covariance Matrix)

### Ma trận Hiệp phương sai cho biết điều gì?

**Ma trận hiệp phương sai** (ký hiệu $\Sigma$) là một ma trận vuông tổng hợp tất cả phương sai và hiệp phương sai của một tập dữ liệu nhiều chiều.

Nó mô tả **hình dạng (shape)** và **hướng (orientation)** của "đám mây" điểm dữ liệu (data cloud).

- **Các phần tử trên đường chéo chính:** Là **phương sai** của từng biến. Chúng cho biết dữ liệu trải rộng bao nhiêu theo mỗi trục (ví dụ: trục X, trục Y).
- **Các phần tử ngoài đường chéo chính:** Là **hiệp phương sai** giữa các cặp biến. Chúng cho biết dữ liệu có xu hướng "nghiêng" hay không.

### Công thức và Cấu trúc

Đối với tập dữ liệu 2 chiều (với 2 biến $X$ và $Y$):

$$
\Sigma = \begin{bmatrix}
\text{Var}(X) & \text{Cov}(X, Y) \\
\text{Cov}(Y, X) & \text{Var}(Y)
\end{bmatrix}
$$=$$
\begin{bmatrix}
\sigma_x^2 & \sigma_{xy} \\
\sigma_{yx} & \sigma_y^2
\end{bmatrix}
$$

**Lưu ý:** Ma trận này luôn **đối xứng**, vì $\text{Cov}(X, Y) = \text{Cov}(Y, X)$.

### Ví dụ cụ thể (2D)

Giả sử chúng ta có dữ liệu về chiều cao (X) và cân nặng (Y) của 3 người:

| Người | Chiều cao (X) (m) | Cân nặng (Y) (kg) |
| :--- | :--- | :--- |
| 1 | 1.6 | 50 |
| 2 | 1.7 | 65 |
| 3 | 1.8 | 70 |

**1. Tính giá trị trung bình:**
- $\mu_x = (1.6 + 1.7 + 1.8) / 3 = 1.7$ m
- $\mu_y = (50 + 65 + 70) / 3 = 61.67$ kg

**2. Tính Phương sai (các phần tử đường chéo):**
- $\text{Var}(X) = \frac{(1.6-1.7)^2 + (1.7-1.7)^2 + (1.8-1.7)^2}{3-1}$
  $= \frac{(-0.1)^2 + 0^2 + (0.1)^2}{2} = \frac{0.01 + 0.01}{2} = \mathbf{0.01}$
- $\text{Var}(Y) = \frac{(50-61.67)^2 + (65-61.67)^2 + (70-61.67)^2}{3-1}$
  $= \frac{(-11.67)^2 + (3.33)^2 + (8.33)^2}{2} = \frac{136.19 + 11.09 + 69.39}{2} = \mathbf{108.34}$

**3. Tính Hiệp phương sai (các phần tử ngoài đường chéo):**
- $\text{Cov}(X, Y) = \frac{(1.6-1.7)(50-61.67) + (1.7-1.7)(65-61.67) + (1.8-1.7)(70-61.67)}{3-1}$
  $= \frac{(-0.1)(-11.67) + (0)(3.33) + (0.1)(8.33)}{2}$
  $= \frac{1.167 + 0 + 0.833}{2} = \frac{2}{2} = \mathbf{1.0}$

**4. Xây dựng Ma trận Hiệp phương sai:**

$$
\Sigma = \begin{bmatrix}
\text{Var}(X) & \text{Cov}(X, Y) \\
\text{Cov}(Y, X) & \text{Var}(Y)
\end{bmatrix}
$$=$$
\begin{bmatrix}
0.01 & 1.0 \\
1.0 & 108.34
\end{bmatrix}
$$

**Phân tích kết quả:**
- $\text{Var}(X) = 0.01$: Phương sai của chiều cao rất nhỏ (dữ liệu phân bố hẹp quanh 1.7m).
- $\text{Var}(Y) = 108.34$: Phương sai của cân nặng lớn hơn nhiều (dữ liệu trải rộng hơn).
- $\text{Cov}(X, Y) = 1.0$: Hiệp phương sai dương, cho thấy có mối quan hệ đồng biến: **người cao hơn có xu hướng nặng cân hơn**.

### 3.8. Công thức Vector hóa (Vectorized Formula) cho Ma trận Hiệp phương sai

Việc tính toán ma trận hiệp phương sai bằng cách lặp qua từng cặp điểm dữ liệu (như ví dụ trên) có thể rất chậm với các bộ dữ liệu lớn. Trong thực tế, chúng ta sử dụng các phép toán ma trận (Đại số tuyến tính) để tính toán nhanh hơn.

Phương pháp này được gọi là "vector hóa".

### Các bước tính toán

**1. Biểu diễn dữ liệu dưới dạng Ma trận $X$**
Giả sử chúng ta có $n$ mẫu (hàng) và $d$ đặc trưng (cột). Trong ví dụ trước, $n=3$ và $d=2$.

$$
X = \begin{bmatrix}
1.6 & 50 \\
1.7 & 65 \\
1.8 & 70
\end{bmatrix}
$$

**2. Tính Vector trung bình $\boldsymbol{\mu}$**
Tính giá trị trung bình cho *từng cột* (từng đặc trưng).

$$
\boldsymbol{\mu} = \begin{bmatrix} \mu_x \\ \mu_y \end{bmatrix} = \begin{bmatrix} 1.7 \\ 61.67 \end{bmatrix}
$$

**3. "Tâm hóa" dữ liệu (Data Centering)**
Trừ vector trung bình $\boldsymbol{\mu}$ từ *mỗi hàng* của $X$. Kết quả là ma trận $X_{\text{centered}}$ (còn gọi là $B$), trong đó trung bình của mỗi cột là 0.

-   Tạo một ma trận trung bình $M$ bằng cách lặp lại vector $\boldsymbol{\mu}$ cho $n$ hàng:
    $$
    M = \begin{bmatrix}
    1.7 & 61.67 \\
    1.7 & 61.67 \\
    1.7 & 61.67
    \end{bmatrix}
    $$

-   Trừ $M$ khỏi $X$:
    $$
    X_{\text{centered}} = X - M = \begin{bmatrix}
    1.6 - 1.7 & 50 - 61.67 \\
    1.7 - 1.7 & 65 - 61.67 \\
    1.8 - 1.7 & 70 - 61.67
    \end{bmatrix}
    $$=$$
    \begin{bmatrix}
    -0.1 & -11.67 \\
    0 & 3.33 \\
    0.1 & 8.33
    \end{bmatrix}
    $$


**4. Công thức Vector hóa**
Công thức ma trận cho ma trận hiệp phương sai (mẫu) là:

$$
\Sigma = \frac{1}{n-1} (X_{\text{centered}})^T (X_{\text{centered}})
$$

Trong đó $(X_{\text{centered}})^T$ là **ma trận chuyển vị** của $X_{\text{centered}}$.

### Áp dụng công thức Vector hóa

-   $$(X_{\text{centered}})^T = \begin{bmatrix}
    -0.1 & 0 & 0.1 \\
    -11.67 & 3.33 & 8.33
    \end{bmatrix}$$ 

-   $$X_{\text{centered}} = \begin{bmatrix}
    -0.1 & -11.67 \\
    0 & 3.33 \\
    0.1 & 8.33
    \end{bmatrix}$$ 

-   Nhân ma trận $(X_{\text{centered}})^T (X_{\text{centered}})$ (kết quả là ma trận $2 \times 2$):
    $$
    \begin{bmatrix}
    (-0.1)^2 + 0^2 + (0.1)^2 & (-0.1)(-11.67) + (0)(3.33) + (0.1)(8.33) \\
    (-11.67)(-0.1) + (3.33)(0) + (8.33)(0.1) & (-11.67)^2 + (3.33)^2 + (8.33)^2
    \end{bmatrix}
    $$

    $$
    = \begin{bmatrix}
    0.02 & 2.0 \\
    2.0 & 216.67
    \end{bmatrix}
    $$

-   **Chia cho $(n-1)$** (với $n=3$, nên $n-1=2$):
    $$
    \Sigma = \frac{1}{2}
    \begin{bmatrix}
    0.02 & 2.0 \\
    2.0 & 216.67
    \end{bmatrix}
    $$=$$
    \begin{bmatrix}
    0.01 & 1.0 \\
    1.0 & 108.335
    \end{bmatrix}
    $$

Kết quả này hoàn toàn trùng khớp với ma trận $\begin{bmatrix} 0.01 & 1.0 \\ 1.0 & 108.34 \end{bmatrix}$ mà chúng ta đã tính toán ở phần trước (sự khác biệt nhỏ là do làm tròn).

<p align="center">
  <img src="1.png" width="400"/>
  <br/>
  <em>Hình 2: Dữ liệu sau khi scale centered.</em>
</p>


Hình ảnh sau khi **scale** data gốc về với mean -> Ta có thể thấy data sau khi **scale** sẽ tạo thành một đám mây dữ liệu như đã đề cập ở trên

### 3.9. Phân tích Thành phần Chính (Principal Component Analysis - PCA)

Chúng ta đã thấy ma trận hiệp phương sai $\Sigma$ mô tả hình dạng và hướng của đám mây dữ liệu. Bây giờ, chúng ta sẽ sử dụng chính thông tin đó để **giảm chiều dữ liệu** (dimensionality reduction).

### PCA là gì?

**PCA** là một kỹ thuật tìm một hệ tọa độ mới (một tập hợp các trục mới) để biểu diễn lại dữ liệu.

- Mục tiêu của PCA là tìm ra các "thành phần chính" (các trục mới) mà ở đó dữ liệu có **phương sai lớn nhất**.

- Nó cho phép chúng ta nén dữ liệu bằng cách loại bỏ các trục (thành phần) chứa ít thông tin (phương sai thấp).

### Mối liên hệ Thần kỳ: PCA và Eigenvectors

Đây là điểm kết nối tất cả các khái niệm lại với nhau:

> **Các Thành phần Chính (Principal Components) chính là các Vector riêng (Eigenvectors) của Ma trận Hiệp phương sai **$\Sigma$**.**

- **Vector riêng (Eigenvector)** của $\Sigma$ cho ta **hướng** của trục mới.

- **Trị riêng (Eigenvalue)** tương ứng cho ta biết **lượng phương sai** (tầm quan trọng) của trục đó.

[Image của một đám mây dữ liệu 2D với các vector riêng (trục thành phần chính)]

Cụ thể:

1. **Thành phần chính 1 (PC1):** Là vector riêng ứng với **trị riêng lớn nhất**. Đây là hướng mà dữ liệu trải dài nhiều nhất (phương sai lớn nhất).

2. **Thành phần chính 2 (PC2):** Là vector riêng ứng với **trị riêng lớn thứ hai**, và *luôn trực giao (vuông góc)* với PC1. Đây là hướng có phương sai lớn thứ nhì.

3. ... và cứ thế cho các chiều dữ liệu cao hơn.

### Các bước thực hiện PCA

Sử dụng lại ví dụ về chiều cao và cân nặng của chúng ta.

**Bước 1: Chuẩn bị dữ liệu**

- Chúng ta đã có dữ liệu đã được "tâm hóa" (centered):

$$X_{\text{centered}} = \begin{bmatrix}
-0.1 & -11.67 \\
0 & 3.33 \\
0.1 & 8.33
\end{bmatrix}$$

**Bước 2: Tính Ma trận Hiệp phương sai (**$\Sigma$**)**

- Chúng ta cũng đã tính được:

$$\Sigma = \begin{bmatrix}
0.01 & 1.0 \\
1.0 & 108.34
\end{bmatrix}$$

**Bước 3: Tìm Trị riêng (Eigenvalues) và Vector riêng (Eigenvectors) của **$\Sigma$

- Bây giờ, chúng ta tìm trị riêng $\lambda$ và vector riêng $\mathbf{v}$ cho ma trận $\Sigma$ này.

- Ta giải phương trình đặc trưng $\det(\Sigma - \lambda I) = 0$:

$$\det \left( \begin{bmatrix}
0.01 - \lambda & 1.0 \\
1.0 & 108.34 - \lambda
\end{bmatrix} \right) = 0$$

- $(0.01 - \lambda)(108.34 - \lambda) - (1.0)(1.0) = 0$

- $\lambda^2 - 108.35\lambda + 1.0834 - 1.0 = 0$

- $\lambda^2 - 108.35\lambda + 0.0834 = 0$

- Giải phương trình bậc hai này, ta được 2 trị riêng:

- $\lambda_1 \approx 108.349$

- $\lambda_2 \approx 0.00077$

- Tìm 2 vector riêng tương ứng (bằng cách giải $(\Sigma - \lambda I)\mathbf{v} = 0$):

- $\mathbf{v}_1 \approx \begin{bmatrix} 0.0092 \\ 0.9999 \end{bmatrix}$ (Đây là **PC1**)

- $\mathbf{v}_2 \approx \begin{bmatrix} -0.9999 \\ 0.0092 \end{bmatrix}$ (Đây là **PC2**)

**Bước 4: Phân tích và Giảm chiều**

- Tổng phương sai = $\lambda_1 + \lambda_2 \approx 108.35$.

- Tỷ lệ phương sai mà PC1 giải thích:
$\frac{\lambda_1}{\lambda_1 + \lambda_2} = \frac{108.349}{108.35} \approx 0.9999$ (tức **99.99%**!)

- Tỷ lệ phương sai mà PC2 giải thích:
$\frac{\lambda_2}{\lambda_1 + \lambda_2} = \frac{0.00077}{108.35} \approx 0.00007$ (tức **0.007%**)

**Kết luận:**

- PC1 ($\mathbf{v}_1$) giải thích gần như *toàn bộ* sự biến thiên trong dữ liệu. PC1 gần như song song với trục Y (cân nặng), điều này hợp lý vì phương sai của cân nặng ($\sigma_y^2=108.34$) lớn hơn rất nhiều so với chiều cao ($\sigma_x^2=0.01$).

- PC2 ($\mathbf{v}_2$) giải thích cực kỳ ít thông tin.

- Do đó, chúng ta có thể **giảm chiều** dữ liệu từ 2D xuống 1D bằng cách chỉ giữ lại PC1.

**Bước 5: Chiếu dữ liệu (Transform Data)**

- Chúng ta tạo ma trận $W$ từ vector riêng ta muốn giữ (chỉ PC1):

$$W = \mathbf{v}_1 = \begin{bmatrix} 0.0092 \\ 0.9999 \end{bmatrix}$$

- Nhân dữ liệu đã tâm hóa $X_{\text{centered}}$ (kích thước $3 \times 2$) với $W$ (kích thước $2 \times 1$):

$$X_{\text{new}} = X_{\text{centered}} \cdot W$$ $$X_{\text{new}} = \begin{bmatrix}
-0.1 & -11.67 \\
0 & 3.33 \\
0.1 & 8.33
\end{bmatrix}
\begin{bmatrix} 0.0092 \\ 0.9999 \end{bmatrix}
$$=$$
\begin{bmatrix}
(-0.1)(0.0092) + (-11.67)(0.9999) \\
(0)(0.0092) + (3.33)(0.9999) \\
(0.1)(0.0092) + (8.33)(0.9999)
\end{bmatrix}
\approx
\begin{bmatrix}
-11.67 \\
3.33 \\
8.33
\end{bmatrix}$$

- Dữ liệu 2D (chiều cao, cân nặng) của chúng ta giờ đã được nén thành dữ liệu 1D, trong khi vẫn giữ được 99.99% thông tin cốt lõi!

<p align="center">
  <img src="3.png" width="400"/>
  <br/>
  <em>Hình 3: Các PC sẽ là các trục cơ sở cho dữ liệu sau khi dùng PCA.</em>
</p>


**Giải thích ngắn gọn về hình ảnh:**

Hình ảnh này cho thấy mối liên hệ trực tiếp giữa ma trận hiệp phương sai và PCA:

1. **Biểu đồ bên phải (Covariance Matrix):**

- Đây là ma trận hiệp phương sai $\Sigma$ của dữ liệu.

- Giá trị `Cov(X, Y) = 3.26` (hiệp phương sai) là số dương, cho thấy X và Y có xu hướng tăng cùng nhau. Đây là lý do tại sao đám mây dữ liệu (bên trái) bị "nghiêng" theo hướng đi lên.

2. **Biểu đồ bên trái (PCA Visualization):**

- Đây chính là đám mây dữ liệu.

- **PC1 (mũi tên xanh lá):** Là **vector riêng** của ma trận hiệp phương sai (bên phải) ứng với **trị riêng lớn nhất**. Nó chỉ ra hướng mà dữ liệu có nhiều thông tin nhất (phương sai lớn nhất).

- **PC2 (mũi tên cam):** Là **vector riêng thứ hai**, luôn vuông góc với PC1. Nó nắm bắt phần thông tin còn lại.

**Tóm lại:** PCA đã tìm ra các vector riêng (PC1, PC2) của ma trận hiệp phương sai để cho chúng ta một hệ tọa độ mới (các mũi tên) mô tả dữ liệu tốt hơn là các trục X, Y ban đầu.


### 3.10. Handle outliers with Hybrid method (IsolationForest + PCA-Mahalanobis)


#### 1. Winsorization: Làm mượt dữ liệu có phân phối lệch mạnh

Trước khi phát hiện ngoại lệ, chúng ta cần đảm bảo rằng các đặc trưng có phân phối lệch mạnh (highly skewed) không làm ảnh hưởng đến mô hình.

Phương pháp **Winsorization** cắt ngưỡng các giá trị cực trị bằng cách thay thế chúng bằng các giá trị biên (quantile) 1% và 99%.

```python
from scipy.stats.mstats import winsorize

def winsorize_series(s, lower_pct=0.01, upper_pct=0.99):
    arr = s.copy().astype(float)
    low = arr.quantile(lower_pct)
    high = arr.quantile(upper_pct)
    return arr.clip(lower=low, upper=high)
```

Điều này giúp dữ liệu ổn định hơn, tránh ảnh hưởng của các điểm ngoại lệ trong giai đoạn phát hiện tiếp theo.

<p align="center">
  <img src="winsorizedpng.png" width="450"/>
  <br/>
  <em>Hình 4: Dữ liệu trước và sau khi áp dụng winsorize.</em>
</p>

#### 2. Phát hiện ngoại lệ bằng mô hình lai (Hybrid Outlier Detection)

Phương pháp lai này kết hợp **IsolationForest** và **PCA-Mahalanobis** nhằm tận dụng ưu điểm của cả hai:

* **Isolation Forest**: dựa trên ý tưởng cô lập điểm bất thường bằng cây nhị phân, hoạt động tốt với dữ liệu phi tuyến.
* **PCA-Mahalanobis**: đo khoảng cách dữ liệu so với phân phối tổng thể sau khi giảm chiều bằng PCA, nhạy với cấu trúc tuyến tính và mối tương quan.

Các bước chính trong hàm `hybrid_outlier_mask`:

1. **Imputation (thay thế giá trị thiếu)** bằng giá trị trung vị.
2. **Chạy Isolation Forest** để gắn nhãn bất thường (`-1`).
<p align="center">
  <img src="isolation-forest.webp" width="450"/>
  <br/>
  <em>Hình 5: Isolation Forest.</em>
</p>

3. **Thực hiện PCA** với mức phương sai giải thích (`pca_var`), sau đó tính **khoảng cách Mahalanobis** cho các điểm.
4. **Xác định mask dữ liệu hợp lệ** — chỉ loại bỏ điểm bị đánh dấu bất thường bởi *cả hai* phương pháp, nhằm đảm bảo tính bảo thủ (conservative filtering).

```python
def hybrid_outlier_mask(X_numeric, contamination=0.03, pca_var=0.95):
    si = SimpleImputer(strategy='median')
    Xf = si.fit_transform(X_numeric)

    # Isolation Forest
    iso = IsolationForest(contamination=contamination, random_state=RANDOM_SEED)
    iso_mask = iso.fit_predict(Xf) == -1

    # PCA + Mahalanobis Distance
    pca = PCA(n_components=pca_var, random_state=RANDOM_SEED)
    pcs = pca.fit_transform(StandardScaler().fit_transform(Xf))

    cov = np.cov(pcs, rowvar=False)
    inv_cov = np.linalg.pinv(cov)
    mean_vec = pcs.mean(axis=0)
    dists = np.sqrt(np.sum((pcs - mean_vec) @ inv_cov * (pcs - mean_vec), axis=1))
    mahal_mask = dists > np.percentile(dists, 100*(1-contamination))

    # Giữ lại điểm hợp lệ (not flagged by both)
    keep = ~(iso_mask & mahal_mask)
    return keep
```

Khi áp dụng:

```python
keep_mask = hybrid_outlier_mask(df_wins[num_cols], contamination=0.03)
print("Kept fraction:", float(keep_mask.mean()))
```

#### 3. Cách sử dụng trong thực tế

* **Bước 1:** Chạy Winsorization để giảm ảnh hưởng của phân phối lệch.
* **Bước 2:** Dùng hàm `hybrid_outlier_mask()` để loại bỏ các điểm cực trị bất thường.
* **Bước 3:** Lưu lại mask và tạo DataFrame sạch:

  ```python
  df_final = df_wins[keep_mask]
  ```