# Polynomial Regression from Scratch

本專案為人工智慧課程中的機器學習原理實作練習，目標是透過四次方多項式回歸資料，理解線性迴歸模型在不同求解方式下的訓練過程，並比較手刻數學公式與 scikit-learn 套件實作的結果差異。

## 專案目標

本專案使用 Python 建立一組帶有雜訊的四次方函數資料，並使用多項式特徵轉換後，分別透過以下方法進行模型訓練與預測：

1. Normal Equation
2. Batch Gradient Descent
3. Ridge Regression with Normal Equation
4. Ridge Regression with Batch Gradient Descent
5. scikit-learn LinearRegression / Ridge / SGDRegressor 套件比較

透過此實作，我希望不只是會使用機器學習套件，而是能理解模型參數是如何被求解、梯度下降如何更新權重，以及正規化如何影響模型訓練結果。

## 使用技術

* Python
* NumPy
* Matplotlib
* scikit-learn
* PolynomialFeatures
* LinearRegression
* Ridge Regression
* SGDRegressor

## 學習重點

### 1. Polynomial Regression

使用 `PolynomialFeatures` 將原始的一維輸入資料轉換為四次方多項式特徵，使線性模型能夠擬合非線性資料。

### 2. Normal Equation

手動實作 Normal Equation，透過矩陣運算直接求解最佳參數：

```python
theta = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)
```

此方法可以直接求得封閉解，適合理解線性迴歸的數學基礎。

### 3. Batch Gradient Descent

手動撰寫 Batch Gradient Descent，透過反覆計算 cost function 的梯度並更新參數，觀察模型如何逐步逼近最佳解。

在實作過程中也發現，當多項式特徵數值較大時，若學習率設定過高，容易導致梯度發散，因此需要調整 learning rate 或搭配 feature scaling。

### 4. Ridge Regularization

加入 L2 正規化，並分別使用 Normal Equation 與 Batch Gradient Descent 進行求解，觀察正規化對模型參數與預測曲線的影響。

正規化項中不懲罰 bias，因此在矩陣中將 bias 對應位置設為 0。

### 5. 手刻公式與套件比較

除了自行實作數學公式，也使用 scikit-learn 的 `LinearRegression`、`Ridge` 與 `SGDRegressor` 進行比較，確認不同實作方式在模型預測結果上的差異。

## 視覺化結果

專案最後將訓練資料、測試資料，以及四種不同方法產生的預測曲線繪製於同一張圖中，方便比較不同求解方式對多項式回歸模型的影響。

圖中包含：

* Training Data
* Testing Data
* Normal Equation 預測曲線
* Batch Gradient Descent 預測曲線
* Ridge Regression 預測曲線
* Ridge + Batch Gradient Descent 預測曲線

## 專案收穫

透過這個練習，我更加理解機器學習模型不只是呼叫套件完成訓練，而是包含資料轉換、矩陣運算、參數更新、梯度下降與正規化等核心概念。
尤其在實作 Batch Gradient Descent 時，實際遇到學習率過大導致模型無法收斂的問題，讓我理解 feature scaling、learning rate 與迭代次數對模型訓練穩定性的影響。

這個專案也讓我能夠將人工智慧課程中學到的理論內容轉換為實際 Python 程式，並透過視覺化方式觀察不同模型訓練方法的結果。
