# Chapter 1 · Features, Labels, Parameters, and Predictions

*The Bridges to AI: From First Model to Modern Transformers*

**Stage 1 · Learning setup**

## 1. Why it matters in AI

A landlord is about to advertise a 50-square-meter apartment with parking. What monthly rent will a tenant agree to pay?

Imagine opening a spreadsheet of past leases. The final column contains the signed rents. You could cover that column with a sheet of paper and try to guess each rent from the other columns. For the apartment about to be advertised, the paper is already there. Nobody has signed a lease yet.

That difference in timing is the starting point for this chapter. **Artificial intelligence (AI)** is the field of building systems that perform tasks such as recognizing speech, answering questions and making predictions. In each case we need to distinguish the information a system can use from the answer we hope it will produce.

### A real example

[Zillow’s Rent Zestimate](https://www.zillow.com/rental-manager/price-my-rental/) gives a property owner an estimate of monthly market rent. An owner can compare it with nearby rentals before choosing an asking price. The eventual lease may have a different amount. Those three numbers answer three different questions.

| Question | Number that answers it |
|:--|:--|
| What does the service estimate? | Estimated market rent |
| What does the owner request? | Advertised asking rent |
| What does the tenant agree to pay? | Signed monthly rent |

We will build a much smaller example from **synthetic data**, meaning records invented for teaching. Our question concerns signed monthly rent in US dollars, excluding utilities, for an ordinary twelve-month lease. We will make the estimate just before the owner chooses an asking price. All the apartments are in the same neighborhood and time period. Our arithmetic illustrates the task without making assumptions about Zillow’s internal methods.

### Four roles in one decision

A **model** is a rule that turns information into an answer. A **feature** is one input to that rule, such as floor area. A **parameter** is an adjustable setting of the rule, such as the dollars it assigns to each square meter. A **prediction** is the answer the rule produces. A **label** is the recorded answer we use to check it, here the rent on the signed lease.

**Machine learning** means using examples to choose settings for a model. The interesting question is whether those settings also give useful answers for new apartments.

> **Your first test.** If a tenant signs for 1,000 dollars after you estimated 980, which number could you have put in a report before the signing? Which one must you wait for?

By the end of the chapter, you will be able to reconstruct a rent rule from three leases, use it on a new apartment, and catch a program that silently compares each prediction with the wrong lease.

<!-- page -->

## 2. Prerequisites and a short recap

You need multiplication, addition, subtraction, division by a nonzero number, and a little Python. We will also use the following ways of organizing numbers. Calculus and probability can wait.

### Numbers, units, and functions

A **scalar** is one number. Keep its unit beside it. Multiplying 50 square meters by 12 dollars per square meter per month cancels the area unit. The symbol $\mathrm{m}^2$ means square meters and $\mathrm{USD}$ means US dollars.

$$
50\,\mathrm{m}^2 \times
12\,\frac{\mathrm{USD}}{\mathrm{m}^2\,\mathrm{month}}
= (50 \times 12)\,\frac{\mathrm{USD}}{\mathrm{month}}
= 600\,\frac{\mathrm{USD}}{\mathrm{month}}.
$$

A **function** is a rule with one output for each allowed input. The notation $g(a)$ means “apply the rule named $g$ to the input $a$.” If $g(a)=12a$, the adjacent symbols $12a$ mean multiplication. Then $g(50)=12\times50=600$. The same input gives the same result as long as this rule stays fixed.

### Lists, tables, and positions

A **vector** is an ordered list of numbers. We write it as a column by default. A **matrix** is a rectangular table of numbers. Its **shape** gives the number of rows first and the number of columns second. Here $\mathbf{v}$ names a vector and $M$ names a matrix.

$$
\mathbf{v}=\begin{bmatrix}50\\1\end{bmatrix},
\qquad
M=\begin{bmatrix}40&0\\50&1\\65&0\end{bmatrix}.
$$

The vector has two entries. The matrix has shape $3\times2$. In a shape, the multiplication sign reads “by.” The **index** of an entry is its position. In the book we count from 1. In Python we count from 0. Thus $M_{2,1}$, the entry in row 2 and column 1, is 50. In a Python list of lists called `M`, that same entry is `M[1][0]`.

### Adding a list of terms

The symbol $\sum$ (capital Greek sigma) tells us to add. In the expression below, $j$ is a position that starts at 1 and ends at 2. The small number below a letter, called a **subscript**, selects an entry.

$$
\sum_{j=1}^{2} v_j
= v_1+v_2
=50+1
=51.
$$

That last sum is valid arithmetic. It would be a poor rent estimate. The 50 measures floor area and the 1 records whether parking is included. We need a way to convert both into monthly dollars before adding them.

<!-- page -->

## 3. Intuition — the taxi meter

Picture a taxi meter. There is a starting charge, a charge for each kilometer traveled, and a fixed airport surcharge on certain trips. Two passengers take different trips. The meter uses the same fare schedule for both.

For an apartment, replace distance with floor area and the airport surcharge with a parking allowance. Imagine setting three dials on a desk calculator.

| Taxi meter | Rent calculator | Setting for this example |
|:--|:--|--:|
| Starting charge | Base amount per month | 300 dollars |
| Rate per kilometer | Monthly rate per square meter | 12 dollars |
| Airport surcharge | Monthly addition for parking | 80 dollars |

We use an **indicator**, a number that is 1 when a condition holds and 0 when it does not. If parking is included, multiplying 80 by 1 keeps the whole allowance. Otherwise multiplying 80 by 0 removes it.

![A 50-square-meter apartment with parking receives a 980-dollar estimate. The signed rent arrives later and reveals a 20-dollar underestimate.](figures/ch01-prediction.svg)

*Figure 1.1 · Read the path from the apartment to the estimate. The signed lease enters only when we check the answer.*

### Which part changes?

If a second apartment is larger, change the area on the calculator. Keep the three dials where they are. If a researcher uses a new set of leases to revise the rate per square meter, change a dial. That change can affect the estimate for every apartment, including the first one.

Choosing settings from recorded examples is called **fitting** or **training**. Applying the chosen settings to an input is called **inference**. Comparing the answers with recorded outcomes is **evaluation**.

A city can set taxi fares by decree. With rents, we usually have to infer a useful schedule from imperfect records. Two apartments of equal size with parking may have different views or lease terms. Our calculator has no dial or input for those differences. It must give those apartments the same answer.

<!-- page -->

## 4. Formal definitions

### 4.1 One apartment

An **example** is one case we want a prediction for. The **target** is the quantity we want to predict. A label is its observed value for a particular example. Predicting a numerical amount such as rent is called **regression**.

We use bold lowercase letters for vectors, an uppercase letter for a matrix, and ordinary lowercase letters for scalars. A **hat** over a symbol marks an estimate. Throughout this chapter all money amounts are monthly unless stated otherwise.

| Symbol | Meaning | Apartment with parking |
|:--|:--|:--|
| $a$ or $x_1$ | Floor area in square meters | 50 |
| $p$ or $x_2$ | Included parking indicator | 1 |
| $\mathbf{x}$ | Ordered vector of features | Area first, parking second |
| $w_1$ | **Weight** multiplying area | 12 dollars per square meter |
| $w_2$ | Weight multiplying parking | 80 dollars when parking is included |
| $\mathbf{w}$ | Ordered vector of the two weights | 12 first, 80 second |
| $b$ | **Bias** or **intercept**, the shared amount added once | 300 dollars |
| $y$ | Label from the signed lease | 1,000 dollars |
| $\hat y$ | Predicted rent, pronounced “y hat” | 980 dollars |

A weight is a parameter that multiplies a feature. The bias is also a parameter. We use the Greek letter $\theta$ (theta) as a short name for the whole collection of parameters. The subscript on $f_\theta$ identifies which settings the function $f$ uses.

$$
\mathbf{x}=\begin{bmatrix}a\\p\end{bmatrix},
\qquad
\mathbf{w}=\begin{bmatrix}w_1\\w_2\end{bmatrix},
\qquad
\theta=(\mathbf{w},b).
$$

Our **model family** is the set of rules obtained by varying those three settings in the following formula.

$$
\hat y=f_\theta(\mathbf{x})=b+w_1a+w_2p.
$$

This rule is **affine**, meaning a weighted sum plus a constant. Machine learning texts commonly call it a linear model with an intercept. In strict linear algebra a linear map must send the zero vector to zero. If we extend the formula to all real-valued input pairs, it defines a linear map exactly when $b=0$.

The **residual** $e$ is the observed amount minus the prediction. We will consistently use $e=y-\hat y$. A positive residual means that the model estimated too little. Without a label the model can still produce a prediction, but we cannot yet compute a residual.

<!-- page -->

### 4.2 A collection of apartments

A **dataset** is a collection of examples. A **labeled dataset** includes the recorded target for each example. Here is the small set we will use to check the calculator. The letters identify rows so that we can keep leases aligned with apartments.

| ID | Area in square meters | Parking included | Signed rent in dollars |
|:--|--:|--:|--:|
| A | 40 | 0 | 780 |
| B | 50 | 1 | 1,000 |
| C | 65 | 0 | 1,050 |

Let $n$ count examples and $d$ count features per example. Here $n=3$ and $d=2$. Let $i$ select a row from 1 through $n$, and let $j$ select a feature from 1 through $d$. Write $x_{ij}$ for the value in row $i$, feature column $j$. Thus $x_{21}=50$ and $x_{22}=1$.

The **feature matrix** $X$ contains one example per row. The **label vector** $\mathbf{y}$ contains the corresponding signed rents in that same order. The row IDs are useful for checking alignment. We do not feed them into the rent rule.

$$
X=
\begin{bmatrix}
40&0\\
50&1\\
65&0
\end{bmatrix},
\qquad
\mathbf{y}=
\begin{bmatrix}
780\\1000\\1050
\end{bmatrix}.
$$

The vector for apartment $i$ is written $\mathbf{x}_i$ in bold, with its entries stacked vertically. The row in $X$ displays those same entries horizontally. The symbol $\mathsf{T}$ means **transpose**, an operation that exchanges rows and columns. For apartment B,

$$
\mathbf{x}_2=\begin{bmatrix}50\\1\end{bmatrix},
\qquad
\mathbf{x}_2^{\mathsf{T}}=\begin{bmatrix}50&1\end{bmatrix}.
$$

Watch the typeface. In the single-apartment formula, $x_2$ is just the parking indicator. Here $\mathbf{x}_2$ in bold is the entire second apartment, with both features.

The **prediction vector** $\hat{\mathbf{y}}$ collects one estimate $\hat y_i$ per row. The **residual vector** $\mathbf{e}$ collects $e_i=y_i-\hat y_i$ in the same order.

> **Count before computing.** There are six feature values, three labels, two weights and one bias. Adding a fourth apartment gives us two more feature values and, eventually, one more label. The same three parameters still suffice.

The number of parameters here is $d+1$ because each of the $d$ columns gets one weight and every row shares a single bias. This count belongs to this model family. Other families can use a different number of settings for the same inputs.

<!-- page -->

## 5. Deriving the prediction rule

### 5.1 From a verbal assumption to an equation

Why add the parking amount? Why multiply the area by a rate? We can answer both questions by stating exactly what we are willing to assume. Write $r(a,p)$ for the predicted rent at area $a$ and parking indicator $p$.

**Step 1. Choose a starting value.** Extend the calculator to zero area with no parking. Name its value $b$.

$$
r(0,0)=b.
$$

This starting value sets the height of the line. A zero-area apartment need never exist. Treating $b$ as an actual market rent would go beyond our data.

**Step 2. Assume a constant rate.** Let $h$ be an amount of extra area. Assume every increase of $h$ square meters adds $w_1 h$ dollars, even for a fractional increase. With no parking, this says

$$
r(a+h,0)-r(a,0)=w_1h.
$$

Call the desired area $s$. Set the starting area to 0 and the increase to $s$. Add $r(0,0)$ to both sides, then replace it with $b$.

$$
\begin{aligned}
r(0+s,0)-r(0,0)&=w_1s\\
r(s,0)-r(0,0)&=w_1s\\
r(s,0)-r(0,0)+r(0,0)&=w_1s+r(0,0)\\
r(s,0)&=w_1s+b.
\end{aligned}
$$

Since $s$ could be any allowed area, we can call it $a$ again. This gives $r(a,0)=b+w_1a$.

**Step 3. Assume parking adds the same amount at every size.** Calling that amount $w_2$ gives

$$
\begin{aligned}
r(a,1)-r(a,0)&=w_2\\
r(a,1)&=r(a,0)+w_2\\
&=b+w_1a+w_2.
\end{aligned}
$$

**Step 4. Combine the cases.** When $p=0$, $w_2p=0$. When $p=1$, $w_2p=w_2$. These are all the allowed values of $p$, so a single expression covers both cases.

$$
\boxed{\hat y=r(a,p)=b+w_1a+w_2p}
$$

The algebra follows from the assumptions. Only evidence from actual leases can tell us whether a constant rate and a fixed parking addition are useful assumptions.

<!-- page -->

### 5.2 From two features to any number of features

Suppose we add a third feature, walking time to the nearest station in minutes. Call that number $x_3$ and its weight $w_3$, measured in monthly dollars per minute. If every additional minute changes the estimate by the same amount, its contribution is $w_3x_3$. A negative weight would lower the estimate as the walk gets longer.

Replace $a$ by $x_1$ and $p$ by $x_2$. The pattern becomes visible.

$$
\begin{aligned}
\text{One feature:}\quad \hat y &= b+w_1x_1\\
\text{Two features:}\quad \hat y &= b+w_1x_1+w_2x_2\\
\text{Three features:}\quad \hat y &= b+w_1x_1+w_2x_2+w_3x_3.
\end{aligned}
$$

For $d$ features we add one product for each index $j$, from 1 through $d$. The dots below mean to continue the same pattern.

$$
\begin{aligned}
\hat y &= b+(w_1x_1+w_2x_2+\cdots+w_dx_d)\\
&= b+\sum_{j=1}^{d}w_jx_j.
\end{aligned}
$$

The **dot product** of two equal-length vectors is the sum of the products of corresponding entries. Here is why row-by-column multiplication does exactly what we need.

$$
\begin{aligned}
\mathbf{w}^{\mathsf{T}}\mathbf{x}
&=\begin{bmatrix}w_1&w_2&\cdots&w_d\end{bmatrix}
\begin{bmatrix}x_1\\x_2\\\vdots\\x_d\end{bmatrix}\\
&=w_1x_1+w_2x_2+\cdots+w_dx_d\\
&=\sum_{j=1}^{d}w_jx_j.
\end{aligned}
$$

The vertical dots stand for the omitted middle entries. A row with $d$ entries meets a column with $d$ entries. Each pair produces one number. Adding the products gives one scalar. Substituting this dot product into our formula gives

$$
\boxed{\hat y=\mathbf{w}^{\mathsf{T}}\mathbf{x}+b.}
$$

**An important accounting detail.** The intercept sits outside the sum. If we put $b$ inside every term, two features would give $(w_1x_1+b)+(w_2x_2+b)=w_1x_1+w_2x_2+2b$. We would have charged the starting fee twice.

<!-- page -->

### 5.3 From one prediction to many

A **batch** is a group of examples processed together. The parameters stay fixed across the group. Start with the answer for row $i$ in the original two-feature model.

$$
\hat y_i=x_{i1}w_1+x_{i2}w_2+b.
$$

Multiply the feature matrix by the weight vector. By the definition of matrix multiplication, each row takes a dot product with the weight vector. For three rows the result is

$$
X\mathbf{w}
=
\begin{bmatrix}
x_{11}&x_{12}\\
x_{21}&x_{22}\\
x_{31}&x_{32}
\end{bmatrix}
\begin{bmatrix}w_1\\w_2\end{bmatrix}
=
\begin{bmatrix}
x_{11}w_1+x_{12}w_2\\
x_{21}w_1+x_{22}w_2\\
x_{31}w_1+x_{32}w_2
\end{bmatrix}.
$$

We still owe each row one intercept. Let $\mathbf{1}_n$ be the column vector of $n$ ones. Multiplying it by $b$ produces $n$ copies of $b$. Add corresponding entries.

$$
\begin{aligned}
X\mathbf{w}+b\mathbf{1}_3
&=\begin{bmatrix}
x_{11}w_1+x_{12}w_2\\
x_{21}w_1+x_{22}w_2\\
x_{31}w_1+x_{32}w_2
\end{bmatrix}
+\begin{bmatrix}b\\b\\b\end{bmatrix}\\
&=\begin{bmatrix}
x_{11}w_1+x_{12}w_2+b\\
x_{21}w_1+x_{22}w_2+b\\
x_{31}w_1+x_{32}w_2+b
\end{bmatrix}
=\begin{bmatrix}\hat y_1\\\hat y_2\\\hat y_3\end{bmatrix}.
\end{aligned}
$$

Changing the row count changes how many times we repeat this calculation. Changing the column count changes how many products are inside each dot product. Therefore for $n$ rows and $d$ columns,

$$
\boxed{\hat{\mathbf{y}}=X\mathbf{w}+b\mathbf{1}_n},
\qquad
\boxed{\mathbf{e}=\mathbf{y}-\hat{\mathbf{y}}}.
$$

| Quantity | Mathematical shape | Why |
|:--|:--|:--|
| $X$ | $n\times d$ | One row per example |
| $\mathbf{w}$ | $d\times1$ | One weight per feature |
| $X\mathbf{w}$ | $n\times1$ | One dot product per row |
| $b\mathbf{1}_n$ | $n\times1$ | One copy of the bias per row |
| $\hat{\mathbf{y}},\mathbf{y},\mathbf{e}$ | Each $n\times1$ | One number per example in each vector |

The labels appear for the first time in the residual formula. They play no part in computing a prediction once we have chosen the settings.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy — one apartment, one feature

Start with an area-only rule. Suppose the monthly base amount is 300 dollars and the rate is 12 dollars per square meter. Apartment A has 40 square meters. Its signed rent is 780 dollars.

**Question.** What could we have predicted before the signing? How far off would we have been?

Cover up the signed rent. There is one feature, $a=40$. The model has two parameters, $b=300$ and $w_1=12$. The subscript $A$ refers to apartment A. Substitute the numbers.

$$
\begin{aligned}
\hat y_A&=b+w_1a\\
&=300+12\times40\\
&=300+480\\
&=780.
\end{aligned}
$$

Now uncover the label.

$$
e_A=y_A-\hat y_A=780-780=0.
$$

This is an exact prediction for one apartment. Does it prove we have found the only possible rule? Try a base of 380 and a rate of 10.

$$
380+10\times40=380+400=780.
$$

Both rules agree at 40 square meters. At 50 square meters the first gives $300+12\times50=900$ and the second gives $380+10\times50=880$. They disagree by 20 dollars. One correct prediction leaves room for very different explanations.

### Example 2 · Medium — isolate the parking term

Apartment B has 50 square meters, includes parking and later rents for 1,000 dollars. Use $b=300$, $w_1=12$ and $w_2=80$. First calculate the price the model would assign to the same area without parking.

$$
\begin{aligned}
r(50,0)&=300+12\times50+80\times0\\
&=300+600+0=900.\\
r(50,1)&=300+12\times50+80\times1\\
&=300+600+80=980.
\end{aligned}
$$

The predicted difference is $980-900=80$ dollars. For the actual apartment, parking is included, so we compare its label to 980. The residual is $1{,}000-980=20$ dollars. The positive sign tells us the estimate was low.

<!-- page -->

### Example 2 continued · Does the gap change with size?

Consider a second pair of apartments at any common area $a$. Give the first parking and the second no parking. Subtract their predictions.

$$
\begin{aligned}
r(a,1)-r(a,0)
&=(b+w_1a+w_2)-(b+w_1a+0)\\
&=b+w_1a+w_2-b-w_1a\\
&=(b-b)+(w_1a-w_1a)+w_2\\
&=0+0+w_2=w_2.
\end{aligned}
$$

The area disappeared from the result. The graph shows what this cancellation means.

![Two parallel prediction lines. At 50 square meters the line with parking is at 980 dollars and the other is at 900 dollars.](figures/ch01-rent-lines.svg)

*Figure 1.2 · At a fixed area, read vertically to compare parking choices. Along either line, adding 10 square meters adds 120 dollars.*

Check the right edge of the plot by hand. With 70 square meters, the area contribution is $12\times70=840$. The two estimates are $300+840=1{,}140$ and $1{,}140+80=1{,}220$. Their gap is still 80.

**What the picture can establish.** Changing the parking input changes the calculator’s answer by exactly 80 dollars. Whether adding a physical parking space would change a particular lease by that amount is a different question. Buildings with parking may also have elevators, better access to transit, or different tenants. The formula alone cannot separate those influences.

**A limitation you can now spot.** Suppose compact apartments consistently show a 40-dollar parking gap and large apartments a 130-dollar gap. Changing $w_2$ moves the entire upper line. No single value gives both gaps. The rule itself would need to change.

<!-- page -->

### Example 3 · Hard — recover all three settings from leases

So far the settings have been given to us. Now erase them. Suppose these three earlier leases obey the same affine rule exactly. We will use the letters D, E and F for these fitting examples, keeping A, B and C for a later check.

| Lease | Area in square meters | Parking | Signed rent in dollars |
|:--|--:|--:|--:|
| D | 30 | 0 | 660 |
| E | 60 | 0 | 1,020 |
| F | 60 | 1 | 1,100 |

**Step 1. Translate each lease into an equation.** An exact fit requires $\hat y=y$ on these three examples. Substitution gives

$$
\begin{aligned}
D:\quad 660&=b+30w_1+0w_2=b+30w_1\\
E:\quad 1020&=b+60w_1+0w_2=b+60w_1\\
F:\quad 1100&=b+60w_1+1w_2=b+60w_1+w_2.
\end{aligned}
$$

**Step 2. Isolate area.** D and E agree on parking. Subtract D from E. The base amount cancels. The area difference is nonzero, so division is allowed.

$$
\begin{aligned}
1020-660&=(b+60w_1)-(b+30w_1)\\
360&=b-b+60w_1-30w_1\\
360&=(60-30)w_1=30w_1\\
360/30&=30w_1/30\\
12&=w_1.
\end{aligned}
$$

**Step 3. Recover the base.** Use D and subtract the area contribution from both sides. The arrow $\Longrightarrow$ reads “therefore.”

$$
660=b+30\times12=b+360
\quad\Longrightarrow\quad
660-360=b+360-360
\quad\Longrightarrow\quad b=300.
$$

**Step 4. Isolate parking.** E and F agree on area. Subtract E from F.

$$
\begin{aligned}
1100-1020&=(b+60w_1+w_2)-(b+60w_1)\\
80&=(b-b)+(60w_1-60w_1)+w_2\\
80&=w_2.
\end{aligned}
$$

**Check.** D gives $300+360=660$, E gives $300+720=1{,}020$, and F gives $300+720+80=1{,}100$. Each setting was forced by one of our steps. These three rows determine a unique exact fit. If all three rows lacked parking, every possible $w_2$ would give the same predictions on them.

<!-- page -->

### Example 4 · Hard — audit a whole batch

Use the settings learned from D, E and F. Freeze them, meaning that we will make no further changes. Predict the rents for A, B and C before looking at their labels.

**Step 1. Multiply each row by the weights.** The first column is area. The second is the parking indicator. Keep that order when arranging the weights.

$$
\begin{aligned}
X\mathbf{w}
&=\begin{bmatrix}40&0\\50&1\\65&0\end{bmatrix}
\begin{bmatrix}12\\80\end{bmatrix}\\
&=\begin{bmatrix}
40\times12+0\times80\\
50\times12+1\times80\\
65\times12+0\times80
\end{bmatrix}
=\begin{bmatrix}480+0\\600+80\\780+0\end{bmatrix}
=\begin{bmatrix}480\\680\\780\end{bmatrix}.
\end{aligned}
$$

**Step 2. Add the base amount once to each row.**

$$
\hat{\mathbf{y}}
=\begin{bmatrix}480\\680\\780\end{bmatrix}
+\begin{bmatrix}300\\300\\300\end{bmatrix}
=\begin{bmatrix}780\\980\\1080\end{bmatrix}.
$$

**Step 3. Reveal the signed rents and subtract in the chosen order.**

$$
\mathbf{e}
=\begin{bmatrix}780\\1000\\1050\end{bmatrix}
-\begin{bmatrix}780\\980\\1080\end{bmatrix}
=\begin{bmatrix}780-780\\1000-980\\1050-1080\end{bmatrix}
=\begin{bmatrix}0\\20\\-30\end{bmatrix}.
$$

| Apartment | Prediction | Label | Residual | Interpretation |
|:--|--:|--:|--:|:--|
| A | 780 | 780 | 0 | Exact |
| B | 980 | 1,000 | 20 | Estimate is 20 too low |
| C | 1,080 | 1,050 | −30 | Estimate is 30 too high |

The signs matter. The residuals sum to $0+20-30=-10$. Yet the total size of the misses is $0+20+30=50$ dollars. Adding signed residuals let two mistakes partially cancel.

The rule fitted D, E and F perfectly and still missed B and C. Real records often disagree even during fitting. Chapter 4 will develop a way to choose a line when no single line passes through every point.

<!-- page -->

## 7. Python — build and check the calculator

### 7.1 NumPy from scratch

**NumPy** is a Python library for numerical arrays. An **array** stores values in a specified shape. A one-dimensional array has a single length. In Python, `(3,)` means a tuple containing one number. The comma matters. An array of shape `(3, 1)` has two dimensions, three rows and one column.

Run the Python blocks in this section in order. You need Python 3.10 or later, NumPy and PyTorch. In a fresh Python environment, the terminal command `python -m pip install numpy torch` installs the libraries. All calculations here can run on a laptop processor. The examples were tested with Python 3.12.14, NumPy 2.3.5 and PyTorch 2.16.0 on a CPU.

First translate the differences from Example 3 into code. The three entries of `rent` must correspond to D, E and F in that order. The function is deliberately restricted to the arrangement of those three leases. We check the assumptions before dividing. The name `np` is a short name for NumPy, and `float` requests numbers with a fractional part.

```python
import numpy as np

def fit_three(area, parking, rent):
    a_d, a_e, a_f = area
    p_d, p_e, p_f = parking
    y_d, y_e, y_f = rent
    if (p_d, p_e, p_f) != (0, 0, 1):
        raise ValueError("Expected no, no, yes for parking")
    if a_d == a_e or a_e != a_f:
        raise ValueError("D and E must differ. E and F must match.")
    rate = (y_e - y_d) / (a_e - a_d)
    base = y_d - rate * a_d
    extra = y_f - y_e
    return np.array([rate, extra], dtype=float), base

w, b = fit_three([30, 60, 60], [0, 0, 1], [660, 1020, 1100])
print(w.tolist(), b)
```

Expected output

```text
[12.0, 80.0] 300.0
```

The function uses signed rents to choose the weights and base. This is a small training procedure with an exact solution. It has no rule for handling a fourth contradictory lease. That is a reason to study more general fitting methods.

**Try a mental edit.** Increase only F’s rent by 15 dollars. Neither the rate nor the base uses F. The parking weight becomes $1{,}115-1{,}020=95$. Only predictions for rows with parking will change.

<!-- page -->

### 7.2 Predict a row, then a batch

We can implement the dot product with a loop. Python’s `zip` pairs entries at the same position. With `strict=True`, available in Python 3.10 and later, it reports unequal lengths instead of silently discarding extra entries. Begin at the base amount and add each feature’s contribution.

```python
def predict_one(row, weights, base):
    total = base
    for value, weight in zip(row, weights, strict=True):
        total = total + value * weight
    return total

X = np.array([[40, 0], [50, 1], [65, 0]], dtype=float)
by_hand = np.array([predict_one(row, w, b) for row in X])
print(by_hand.tolist())
```

For the batch calculation, `@` means matrix multiplication. With a two-dimensional matrix and a one-dimensional weight array it returns a one-dimensional array of row results. **Broadcasting** means applying an operation across compatible shapes by reusing values where needed. Adding the scalar `b` reuses it for every prediction.

```python
def predict_batch(X, weights, base):
    if X.ndim != 2 or weights.shape != (X.shape[1],):
        raise ValueError("Use a matrix and one weight per column")
    if np.ndim(base) != 0:
        raise ValueError("The base must be a scalar")
    return X @ weights + base

pred = predict_batch(X, w, b)
y = np.array([780, 1000, 1050], dtype=float)
assert pred.shape == y.shape == (3,)
residuals = y - pred
np.testing.assert_allclose(pred, by_hand)
np.testing.assert_allclose(pred, [780, 980, 1080])
np.testing.assert_allclose(residuals, [0, 20, -30])
print(pred.tolist())
print(residuals.tolist())
```

Combined output from these two blocks

```text
[780.0, 980.0, 1080.0]
[780.0, 980.0, 1080.0]
[0.0, 20.0, -30.0]
```

The attribute `ndim` counts dimensions. An **assertion** checks a condition and raises an error if it fails. The function `assert_allclose` checks numerical agreement within a small tolerance, allowing tiny differences from storing fractions on a computer. We check shape separately because an unintended shape can still produce a numerical result.

<!-- page -->

### 7.3 PyTorch from scratch

**PyTorch** is a library for numerical computation and building trainable models. Its main container, a **tensor**, is an array with one or more dimensions or even a single scalar with zero dimensions. We will use ordinary arithmetic on tensors before trying a built-in layer.

The argument `dtype` selects a number format. Here `torch.float64` stores each number using 64 binary digits, matching our NumPy arrays. The method `unbind()` separates a one-dimensional tensor into individual scalar tensors. The function `stack` collects scalars into a vector.

```python
import torch

dtype = torch.float64
areas = torch.tensor([30, 60, 60], dtype=dtype)
rents = torch.tensor([660, 1020, 1100], dtype=dtype)
a_d, a_e, a_f = areas.unbind()
y_d, y_e, y_f = rents.unbind()

# D and E have no parking. E and F have equal area.
assert a_e != a_d and a_e == a_f
rate = (y_e - y_d) / (a_e - a_d)
extra = y_f - y_e
wt = torch.stack([rate, extra])
bt = y_d - rate * a_d

Xt = torch.tensor([[40, 0], [50, 1], [65, 0]], dtype=dtype)
yt = torch.tensor([780, 1000, 1050], dtype=dtype)
pred_t = Xt @ wt + bt
assert pred_t.shape == yt.shape == (3,)
errors_t = yt - pred_t

torch.testing.assert_close(wt, torch.from_numpy(w))
torch.testing.assert_close(bt, torch.tensor(b, dtype=dtype))
torch.testing.assert_close(pred_t, torch.from_numpy(pred))
torch.testing.assert_close(errors_t, torch.from_numpy(residuals))
print(pred_t.tolist())
print(errors_t.tolist())
```

Expected output

```text
[780.0, 980.0, 1080.0]
[0.0, 20.0, -30.0]
```

The PyTorch calculation reconstructs the parameters from the leases independently. Only the checks at the end use NumPy’s results. The conversion `torch.from_numpy` lets PyTorch compare tensors on both sides of a check. If you reverse the order of the two PyTorch weights, the first comparison with NumPy catches the mix-up before you inspect any predictions.

<!-- page -->

### 7.4 Find the same rule inside a PyTorch layer

A **layer** is a reusable operation inside a model. PyTorch’s `torch.nn.Linear` layer computes an affine rule. Specify two input features and one output per example. The layer starts with its own settings. We will replace them with the ones we fitted.

The layer stores one **row** of weights per output. For one output and two inputs its weight table has shape `(1, 2)`. Our earlier `wt` has shape `(2,)`. The method `reshape` rearranges the dimensions without changing the order or number of values.

A **gradient** records how a quantity changes with respect to adjustable settings. PyTorch can track operations for later gradient calculation. We have already obtained the settings by subtraction, so `torch.no_grad()` tells the library to skip that tracking while we copy the numbers and evaluate the layer.

```python
layer = torch.nn.Linear(in_features=2, out_features=1, dtype=dtype)

with torch.no_grad():
    layer.weight.copy_(wt.reshape(1, 2))
    layer.bias.copy_(bt.reshape(1))
    column = layer(Xt)

assert column.shape == (3, 1)
flat = column.squeeze(-1)
assert flat.shape == (3,)
torch.testing.assert_close(flat, pred_t)
print(tuple(layer.weight.shape), tuple(layer.bias.shape))
print(column.tolist())
print(flat.tolist())
```

Expected output

```text
(1, 2) (1,)
[[780.0], [980.0], [1080.0]]
[780.0, 980.0, 1080.0]
```

The trailing underscore in `copy_` means the method changes the existing tensor. The argument `-1` in `squeeze(-1)` selects the last dimension. This operation removes that dimension if it has length 1.

| Expression | Shape with three apartments | Shape with one apartment |
|:--|:--|:--|
| Input matrix | `(3, 2)` | `(1, 2)` |
| Layer output | `(3, 1)` | `(1, 1)` |
| After `squeeze(-1)` | `(3,)` | `(1,)` |

Calling `squeeze()` with no argument removes *all* length-one dimensions. On a single apartment it would also remove the batch dimension, leaving a scalar. Specifying the last dimension keeps the code consistent as the number of apartments changes.

<!-- page -->

## 8. Common mistakes

### The program runs, but the question has changed

**Using a future value.** Suppose a deposit is set equal to one month’s rent when the lease is signed. An old spreadsheet may contain that deposit in every row. Using it to estimate rent before advertising would give away the answer. This is **target leakage**, the use of information about the outcome that would be unavailable at prediction time. Write the decision time above the spreadsheet and check every column against it.

**Changing a unit without changing its weight.** A 50-square-meter apartment is five units of ten square meters each. Typing 5 with the old rate gives $300+12\times5+80=440$. The correct rate is $12\times10=120$ per larger unit. Now $300+120\times5+80=980$.

**Treating unknown as no.** A blank parking entry tells us the record is incomplete. A zero asserts that parking is absent. Ask for clarification or give two conditional estimates, 900 without parking and 980 with it. Those are two model scenarios. A signed lease could fall outside both.

### The numbers look reasonable, but the rows are wrong

**Swapping columns.** Reversing B’s features while keeping the weights fixed produces $300+12\times1+80\times50=4{,}312$. Both arrays still have two entries. Give columns names, enforce the order and check that parking values belong to the allowed pair 0 and 1.

**Sorting only one array.** If labels are sorted separately from apartments, subtraction pairs rents with the wrong predictions. Keep each ID attached until the rows have been aligned. An assertion about shape alone cannot detect this error.

**Broadcasting into a table.** Subtract a column of predictions of shape `(3, 1)` from labels of shape `(3,)`. NumPy aligns the trailing dimensions, treats the labels like a row of shape `(1, 3)` and expands both directions. Now every rent is compared with every prediction.

```python
wrong = y - pred.reshape(3, 1)
print(wrong.shape, wrong[0].tolist())
assert wrong.shape == (3, 3)
assert y.shape == pred.shape
right = y - pred
np.testing.assert_allclose(right, [0, 20, -30])
```

The program prints the shape `(3, 3)` and the first row as `[0.0, 220.0, 270.0]`. It compares **all three labels** with the first prediction, 780. Only the first entry answers our question about A.

> **A debugging habit.** Write down the expected unit, shape and one hand-computed answer before running the code. Each detects a different kind of error.

<!-- page -->

## 9. Ten exercises

Try these with paper first. Show units for prices and shapes for arrays. Unless a question specifies a different rule, use $\hat y=300+12a+80p$ and $e=y-\hat y$. The [full solutions](#solutions-to-the-ten-exercises) follow the mini project so you can work without seeing the answers.

### Easy · Identify and compute

**1. The decision clock.** A shop wants to predict the number of loaves it will sell tomorrow. At closing time today it knows tomorrow’s weekday, the current weather forecast and today’s sales. Later it will record tomorrow’s actual rainfall and tomorrow’s sales. Which entries can be features? Which is the label? The shop estimates 94 loaves and later sells 87. Identify the prediction and compute the residual.

**2. A new lease.** An apartment has 48 square meters and no included parking. It rents for 900 dollars. Identify the input, the parameters and the label. Compute the prediction and interpret the signed residual. Which quantities change if the landlord corrects the signed rent to 890?

**3. Count the settings.** A dataset has 120 apartments. Each has area, parking, bedroom count and walking time to a station. An affine model predicts one rent. Give the mathematical shapes of the feature matrix, weights, bias, predictions and labels. How many adjustable scalars are there? Repeat the count after adding 30 apartments.

### Medium · Derive and debug

**4. A different kind of meter.** A courier estimates delivery time as 9 minutes of preparation, 2.5 minutes per kilometer, and 6 extra minutes if a bridge crossing is required. Express this as a dot product plus a bias. Predict the time for a 4.8-kilometer trip with a crossing. The delivery takes 31 minutes. Find the residual and explain its sign.

**5. Learn a rule.** Three signed leases have entries in the order (area, parking, rent). They are $(25,0,600)$, $(45,0,900)$ and $(45,1,970)$. Derive all three settings of an exact affine fit. Predict the rent of a 37-square-meter apartment with parking and check the result against the 45-square-meter lease with parking.

**6. Change the measuring stick.** A colleague stores area in tens of square meters and uses 1 for *no parking* and 0 for parking. Call the new features $u=a/10$ and $q=1-p$. Rewrite the original rule using only $u$ and $q$. Verify it on B. Explain why the bias changes.

**7. Four answers for two leases.** A program stores labels as `[800, 1000]` and predictions as `[[780], [980]]`. Work out the entire result of subtracting the prediction array from the label array under NumPy broadcasting. Which entries are valid residuals? Repair the calculation and give a check that catches the original bug.

<!-- page -->

### Hard · Investigate what a model can learn

**8. Two explanations fit perfectly.** You have two leases, $(40,0,780)$ and $(50,1,980)$. A colleague claims these prove that parking contributes 80 dollars.

1. Write the two equations and eliminate the bias.
2. Find the weight for parking and the bias in terms of the area weight.
3. Give two distinct settings that both fit the leases. Compare their predictions for $(50,0)$.
4. Name one extra lease whose label would separate your two explanations. Explain why a duplicate of the first row would not help if its rent were unchanged.

**9. When the gap grows.** These are four hypothetical lease amounts in dollars. Assume we require an exact fit.

| Area in square meters | Without parking | With parking |
|--:|--:|--:|
| 40 | 780 | 840 |
| 60 | 1,020 | 1,120 |

1. Prove that the original three-parameter family cannot fit all four leases.
2. Introduce a third feature equal to the product $ap$. Its weight is $c$. The new rule is $\hat y=b+w_1a+w_2p+cap$. Derive the four settings.
3. What rent does this rule predict for 50 square meters with parking? What is the predicted parking gap there? Explain how the two lines would differ from Figure 1.2.

**10. Same averages, different apartments.** A colleague gets exactly the right *average* predicted rent for a batch and declares success. The **average** of a nonempty list is its sum divided by its length. Use the following arrays, whose rows are in the same order.

$$
X=\begin{bmatrix}35&1\\45&0\\55&1\end{bmatrix},
\qquad
\mathbf{y}=\begin{bmatrix}820\\810\\1050\end{bmatrix}.
$$

1. Compute each prediction and residual under the original chapter rule.
2. Compare the two averages. How many individual predictions are exact?
3. Add the same amount $k$ to the bias for all three apartments. Derive the new residual of each apartment. Could a single $k$ make all three residuals zero?
4. Write a NumPy check that compares every prediction with its corresponding label. Require matching shapes and flag any miss of more than 15 dollars. Which apartments should be flagged?

> **Before checking your work.** Pick one numerical answer and explain what it would mean to the person using the prediction. If you cannot tell whether the amount is a rent, a rate or an error, return to the units.

<!-- page -->

## 10. One-page summary and mini project

### The chapter on one page

**Start with a decision.** What do we want to predict, when will we predict it, and what will count as the recorded answer? Our decision time is before advertising. The target is the monthly rent on the eventual lease.

| Role | Question | Apartment B |
|:--|:--|:--|
| Features $\mathbf{x}$ | What do we know now? | 50 square meters, parking included |
| Parameters $\mathbf{w},b$ | What settings are shared? | Weights 12 and 80, base 300 |
| Prediction $\hat y$ | What does the rule say? | 980 dollars |
| Label $y$ | What was signed? | 1,000 dollars |
| Residual $e$ | How much did we miss by? | 20 dollars too low |

**One apartment.** Pair each feature with its own weight. Add the intercept once. Each contribution must end up in the same units as the target.

$$
\hat y=b+\sum_{j=1}^d w_jx_j
=\mathbf{w}^{\mathsf T}\mathbf{x}+b
=300+12\times50+80\times1=980.
$$

**Many apartments.** With $n$ apartments and $d$ features, the matrix $X$ has shape $n\times d$. Each row produces one answer. The same $d+1$ adjustable numbers are used for every row.

$$
\hat{\mathbf{y}}=X\mathbf{w}+b\mathbf{1}_n,
\qquad \mathbf{e}=\mathbf{y}-\hat{\mathbf{y}}.
$$

**Fit, predict, check.** During fitting, use labels to choose settings. For inference, use features and the fitted settings. At evaluation, pair each prediction with its own label. With our sign convention, positive residuals mean underestimates and negative residuals mean overestimates.

**Read the geometry.** An extra square meter changes the estimate by $w_1$ at fixed parking. Switching parking from 0 to 1 changes it by $w_2$ at fixed area. A constant parking addition gives parallel lines. These are properties of the model. They do not establish what would happen if someone changed the building.

**Read the code.** For `X.shape == (n, d)` and `w.shape == (d,)`, the expression `X @ w + b` returns `(n,)`. A PyTorch layer with one output returns `(n, 1)`. Match the label shape before subtracting. Preserve the row order and the feature order.

> **Explain it from memory.** In B’s record, 50 describes an apartment, 12 describes a shared relationship, 980 describes the model’s answer, and 1,000 describes the lease. If the lease disappears, which of the four can you still compute or look up?

<!-- page -->

### Mini project · Should the calculator use parking?

**Time budget** · About 25 minutes on a laptop. No downloads beyond the libraries in Section 7 are required.

You are preparing a short recommendation for a housing office. One proposed calculator uses only area. The other adds 80 dollars when parking is included. Keep the base at 300 and the area weight at 12 for both. This comparison isolates what happens when you change just the parking setting. Neither calculator gets to revise its settings using the records below.

| ID | Area in square meters | Parking | Signed rent in dollars |
|:--|--:|--:|--:|
| G | 35 | 0 | 740 |
| H | 45 | 1 | 910 |
| I | 55 | 0 | 945 |
| J | 70 | 1 | 1,140 |

**How to score a calculator.** The **absolute value** of a number, written with vertical bars, is its distance from zero. Thus $|20|=20$ and $|-20|=20$. To give every missed dollar the same importance, sum the absolute residuals. Call that total $S$. A smaller value wins on these four leases.

$$
S=|e_G|+|e_H|+|e_I|+|e_J|.
$$

**Your task**

1. Write down both predictions for H before opening Python. Use that pair as a check.
2. Create a four-row input matrix in the order G, H, I, J. Keep labels in a separate vector. Express both calculators using two weights each. What parking weight makes the first one ignore parking?
3. Compute both prediction vectors in NumPy. Print a table with the ID, signed rent, both predictions and both residuals. Calculate both scores.
4. Recompute the predictions with PyTorch and check agreement with NumPy. Explain why G and I receive the same estimate from both rules.
5. The office discovers a transcription error. The correct label for J is 1,220. Predict how the ranking will change before rerunning the score. Keep the corrected labels separate.
6. A 52-square-meter apartment with parking arrives without a signed lease. Give both estimates and explain what you cannot compute yet.

**Deliverable.** Turn in the table and a short note that states which rule wins under each version of the records. Name the single lease responsible for the reversal. Explain why four leases from one neighborhood are too little evidence to recommend a policy for a whole city.

Try the project before reading the reference implementation on the next page.

<!-- page -->

### Mini project · Reference implementation

Here is a complete script you can run independently. The function `np.abs` takes the absolute value of each entry and `sum()` adds the entries. The method `copy()` creates an independent array, so correcting J leaves the original record available for comparison.

```python
import numpy as np
import torch

ids = ["G", "H", "I", "J"]
X_new = np.array([[35, 0], [45, 1], [55, 0], [70, 1]], float)
signed = np.array([740, 910, 945, 1140], float)
area_only = np.array([12, 0], float)
with_parking = np.array([12, 80], float)

def estimate(X, weights):
    result = X @ weights + 300
    check = torch.from_numpy(X) @ torch.from_numpy(weights) + 300
    torch.testing.assert_close(check, torch.from_numpy(result))
    return result

def score(labels, prediction):
    assert labels.shape == prediction.shape
    return np.abs(labels - prediction).sum()

first = estimate(X_new, area_only)
second = estimate(X_new, with_parking)
assert (first[1], second[1]) == (840, 920)
assert first.shape == second.shape == signed.shape
rows = zip(ids, signed, first, second, signed-first, signed-second,
           strict=True)
for row in rows:
    print(*row)

corrected = signed.copy()
corrected[3] = 1220
for labels in (signed, corrected):
    print(score(labels, first), score(labels, second))

unseen = np.array([[52, 1]], float)
for weights in (area_only, with_parking):
    print(estimate(unseen, weights).item())
```

The star in `print(*row)` passes the row’s entries to `print` one at a time. The method `item()` extracts the single number from a one-element array.

| ID | Label | Area only | With parking term | First residual | Second residual |
|:--|--:|--:|--:|--:|--:|
| G | 740 | 720 | 720 | 20 | 20 |
| H | 910 | 840 | 920 | 70 | −10 |
| I | 945 | 960 | 960 | −15 | −15 |
| J | 1,140 | 1,140 | 1,220 | 0 | −80 |

<!-- page -->

### Mini project · Read the evidence

**Check H first.** The area contribution is $45\times12=540$. Adding 300 gives 840 dollars. Parking adds 80, so the second rule gives 920. The signed lease is 910. The first rule misses low by 70 and the second misses high by 10.

**Compare the original records.** The subscripts “area” and “parking” identify the two calculators. Each term below comes from one row of the table, in order.

$$
\begin{aligned}
S_{\text{area}}&=|20|+|70|+|-15|+|0|\\
&=20+70+15+0=105,\\
S_{\text{parking}}&=|20|+|-10|+|-15|+|-80|\\
&=20+10+15+80=125.
\end{aligned}
$$

The parking term helps on H by $70-10=60$ dollars. It hurts on J by $80-0=80$ dollars. For G and I the parking indicator is zero, so both parking contributions vanish. The net increase in missed dollars is $80-60=20$.

**Correct J.** Its predictions remain 1,140 and 1,220. Only the comparison changes. The new residuals for J are $1{,}220-1{,}140=80$ and $1{,}220-1{,}220=0$.

$$
\begin{aligned}
S_{\text{area}}&=20+70+15+80=185,\\
S_{\text{parking}}&=20+10+15+0=45.
\end{aligned}
$$

**Predict the new lease.** With 52 square meters, $12\times52=624$. The area-only estimate is $300+624=924$. Including parking gives $924+80=1{,}004$. Neither residual is known. The label has yet to arrive.

> **A sample note to the housing office.** The area-only rule missed by 105 dollars in total on the original records, compared with 125 for the parking rule. Correcting lease J reverses the result. The parking rule then misses by 45 dollars in total, compared with 185. Please verify J against the lease and check more properties across neighborhoods before selecting a citywide rule.

This comparison answers a deliberately narrow question about two fixed calculators. A separate study could fit a new base and area rate for the area-only rule. Those new settings could change its score. Keep the claims in a report as specific as the experiment that produced them.

**Looking ahead.** We had signed leases to learn from. What if the records contained only apartment descriptions? What if the system had to choose an action and observe the outcome? Chapter 2 asks where the evidence for learning comes from.

<!-- page -->

## Solutions to the ten exercises

### 1. The decision clock

The prediction is made at closing time today. Freeze the information available at that instant. Tomorrow’s weekday is already known. The current weather forecast is already published, and today’s sales have been counted. All three are possible features.

Tomorrow’s actual rainfall arrives later. Substituting it for today’s forecast would give the model information that the person placing the order does not have. Tomorrow’s sales are the target, and the recorded count of 87 is the label.

$$
\hat y=94,\qquad y=87,\qquad e=y-\hat y=87-94=-7.
$$

The shop overestimated sales by seven loaves. If the shop sold out, the number sold might be smaller than the number customers wanted. We can answer the question about sales with these records. Demand would be a different target.

### 2. A new lease

The features are 48 square meters and a parking indicator of 0. The parameters are $w_1=12$, $w_2=80$ and $b=300$. The original label is 900 dollars.

$$
\begin{aligned}
\hat y&=300+12\times48+80\times0\\
&=300+576+0=876,\\
e&=900-876=24.
\end{aligned}
$$

The estimate is 24 dollars below the signed rent. Correcting the label to 890 changes the residual to $890-876=14$. Both the recorded label and the derived residual change. The inputs and fitted settings are untouched, so the original prediction remains 876.

### 3. Count the settings

There are $n=120$ rows and $d=4$ feature columns. Four products enter one prediction, so we need four weights. One shared intercept brings the count to $4+1=5$ adjustable scalars.

| Object | Before adding apartments | After adding apartments |
|:--|:--|:--|
| Feature matrix $X$ | $120\times4$ | $150\times4$ |
| Weight vector $\mathbf{w}$ | $4\times1$ | $4\times1$ |
| Bias $b$ | One scalar | One scalar |
| Prediction vector $\hat{\mathbf{y}}$ | $120\times1$ | $150\times1$ |
| Label vector $\mathbf{y}$ | $120\times1$ | $150\times1$ |

Adding 30 examples gives $120+30=150$ rows. The number of feature columns is unchanged. The same five adjustable scalars are enough, even if we later decide to fit their values again.

<!-- page -->

### 4. A different kind of meter

Let $s$ be the trip distance in kilometers and $t$ be 1 if a bridge is required and 0 otherwise. The ordered inputs are distance and bridge indicator. Their weights are 2.5 minutes per kilometer and 6 minutes for a crossing. The bias is 9 minutes.

$$
\begin{aligned}
\hat y
&=\begin{bmatrix}2.5&6\end{bmatrix}\begin{bmatrix}s\\t\end{bmatrix}+9\\
&=2.5s+6t+9\\
&=2.5\times4.8+6\times1+9\\
&=12+6+9=27.
\end{aligned}
$$

The residual is $31-27=4$ minutes. The positive sign means the courier needed four minutes longer than the estimate allowed.

### 5. Learn a rule

Use the two leases without parking to isolate the effect of area. Substitute the three records into the model.

$$
\begin{aligned}
600&=b+25w_1,\\
900&=b+45w_1,\\
970&=b+45w_1+w_2.
\end{aligned}
$$

Subtract the first equation from the second. Then substitute the result into the first equation. Finally subtract the second equation from the third.

$$
\begin{aligned}
900-600&=(b+45w_1)-(b+25w_1)\\
300&=(45-25)w_1=20w_1\\
w_1&=300/20=15,\\
b&=600-25\times15=600-375=225,\\
w_2&=970-900=70.
\end{aligned}
$$

At 37 square meters with parking, the model gives

$$
\begin{aligned}
\hat y&=225+15\times37+70\times1\\
&=225+555+70=850.
\end{aligned}
$$

The fitting example with parking has 45 square meters and rent 970. The new apartment has $45-37=8$ fewer square meters. At 15 dollars per square meter we subtract $8\times15=120$ dollars. The independent calculation gives $970-120=850$, as required.

<!-- page -->

### 6. Change the measuring stick

We know $u=a/10$. Multiplying both sides by 10 gives $10u=a$. We also know $q=1-p$. Adding $p$ to both sides gives $q+p=1$. Subtracting $q$ gives $p=1-q$. Substitute both expressions into the original rule.

$$
\begin{aligned}
\hat y&=300+12a+80p\\
&=300+12(10u)+80(1-q)\\
&=300+120u+80-80q\\
&=380+120u-80q.
\end{aligned}
$$

The new bias is 380, the new area weight is 120 and the new indicator weight is negative 80. In this representation a zero indicator means parking **is included**. Its 80-dollar allowance is already in the base. A value of 1 removes that allowance.

For B, $u=50/10=5$ and $q=1-1=0$. The new formula gives $380+120\times5-80\times0=380+600=980$. The prediction stayed fixed even though all three numbers describing the model changed.

### 7. Four answers for two leases

Treat the labels of shape `(2,)` as a row. The two predictions form a column of shape `(2, 1)`. Broadcasting repeats the row vertically and the column horizontally. Subtract corresponding entries in the two expanded tables.

$$
\begin{aligned}
\begin{bmatrix}800&1000\\800&1000\end{bmatrix}
-\begin{bmatrix}780&780\\980&980\end{bmatrix}
&=\begin{bmatrix}
800-780&1000-780\\
800-980&1000-980
\end{bmatrix}\\
&=\begin{bmatrix}20&220\\-180&20\end{bmatrix}.
\end{aligned}
$$

Only the top-left and bottom-right entries compare matching leases. Both residuals should be 20. Check the original shapes before repairing them, then check equality immediately before subtraction.

```python
import numpy as np

labels = np.array([800, 1000])
column = np.array([[780], [980]])
assert column.shape == (len(labels), 1)
predictions = column.squeeze(axis=-1)
assert labels.shape == predictions.shape
np.testing.assert_array_equal(labels - predictions, [20, 20])
```

Replacing `predictions` by the original `column` in the equality check would compare `(2,)` with `(2, 1)` and stop the program before the incorrect subtraction.

<!-- page -->

### 8. Two explanations fit perfectly

**Eliminate the base.** Apply the exact-fit condition to the two leases.

$$
\begin{aligned}
780&=b+40w_1,\\
980&=b+50w_1+w_2.
\end{aligned}
$$

Both area and parking change between leases. Subtract the first equation from the second and collect like terms.

$$
\begin{aligned}
980-780&=(b+50w_1+w_2)-(b+40w_1)\\
200&=(b-b)+(50-40)w_1+w_2\\
200&=10w_1+w_2.
\end{aligned}
$$

**Describe the freedom we have left.** Subtract $10w_1$ from both sides of the last equation to obtain $w_2=200-10w_1$. Subtract $40w_1$ from both sides of the first lease equation to obtain $b=780-40w_1$. We are free to choose $w_1$ and then compute the other two settings.

**Choose two different rates.**

| Setting | First explanation | Second explanation |
|:--|:--|:--|
| $w_1$ | 12 | 15 |
| $w_2$ | $200-120=80$ | $200-150=50$ |
| $b$ | $780-480=300$ | $780-600=180$ |

Check both against the records.

$$
\begin{aligned}
r_{\text{first}}(40,0)&=300+480=780,\\
r_{\text{second}}(40,0)&=180+600=780,\\
r_{\text{first}}(50,1)&=300+600+80=980,\\
r_{\text{second}}(50,1)&=180+750+50=980.
\end{aligned}
$$

**Find a case where they disagree.** At $(50,0)$ the rates give $300+12\times50=900$ and $180+15\times50=930$. A lease for $(50,0,900)$ would agree exactly with the first rule and miss the second by 30 dollars. It also lets us compare two 50-square-meter apartments that differ only in the parking input.

An identical copy of the first lease repeats the equation $780=b+40w_1$. Every setting that satisfied it before still satisfies it. When different settings produce exactly the same predictions on all available inputs, those settings are **not identifiable** from those inputs alone.

<!-- page -->

### 9. When the gap grows

**Test the old family.** At area 40 the parking gap is $840-780=60$. At area 60 it is $1{,}120-1{,}020=100$. The derivation in Example 2 forces both gaps to equal the same number $w_2$. Since $60$ and $100$ are different, no member of that family can fit all four records.

**Find the line without parking.** In the expanded rule $b+w_1a+w_2p+cap$, setting $p=0$ makes both $w_2p$ and $cap$ zero. Use the two remaining equations.

$$
\begin{aligned}
780&=b+40w_1,\\
1020&=b+60w_1,\\
1020-780&=(b+60w_1)-(b+40w_1),\\
240&=20w_1,\\
w_1&=240/20=12,\\
b&=780-40\times12=780-480=300.
\end{aligned}
$$

**Find the changing gap.** Setting $p=1$ now gives $b+w_1a+w_2+ca$. Subtracting the no-parking expression $b+w_1a$ leaves $w_2+ca$. Insert the observed differences.

$$
\begin{aligned}
60&=w_2+40c,\\
100&=w_2+60c,\\
100-60&=(w_2+60c)-(w_2+40c),\\
40&=20c,\\
c&=40/20=2,\\
w_2&=60-40\times2=60-80=-20.
\end{aligned}
$$

**Make the prediction.** At 50 square meters the no-parking estimate is $300+12\times50=900$. The parking gap is $-20+2\times50=-20+100=80$. The full prediction is $900+80=980$ dollars.

An **interaction** means that the effect of changing one feature depends on the value of another. The product $ap$ creates such an interaction. With parking, the formula simplifies to

$$
300+12a-20+2a=(300-20)+(12+2)a=280+14a.
$$

Without parking it remains $300+12a$. The lines rise by 14 and 12 dollars per square meter respectively. They are no longer parallel. The negative weight of $-20$ is the parking gap at zero area, far outside our observations. It does not imply a negative gap on these leases.

<!-- page -->

### 10. Same averages, different apartments

**Predict each rent and evaluate the matching lease.**

$$
\begin{aligned}
\hat y_1&=300+12\times35+80=300+420+80=800,\\
\hat y_2&=300+12\times45+0=300+540=840,\\
\hat y_3&=300+12\times55+80=300+660+80=1040.
\end{aligned}
$$

The residuals are $820-800=20$, $810-840=-30$ and $1{,}050-1{,}040=10$. None is zero.

**Compare averages.** Both sums are 2,680. Dividing each by the same number of examples gives exactly the same average.

$$
\begin{aligned}
\text{Average prediction}
&=(800+840+1040)/3=(1640+1040)/3=2680/3,\\
\text{Average label}
&=(820+810+1050)/3=(1630+1050)/3=2680/3.
\end{aligned}
$$

The signed misses cancel because $20-30+10=0$. The agreement of the averages conceals three individual errors.

**Shift the intercept.** Let $\hat y_i'$ and $e_i'$ denote the prediction and residual after adding $k$ to the base. The prime mark means “after the change.”

$$
\begin{aligned}
\hat y_i'&=(b+k)+w_1x_{i1}+w_2x_{i2}\\
&=(b+w_1x_{i1}+w_2x_{i2})+k=\hat y_i+k,\\
e_i'&=y_i-(\hat y_i+k)=(y_i-\hat y_i)-k=e_i-k.
\end{aligned}
$$

The new residuals are $20-k$, $-30-k$ and $10-k$. Setting them all to zero would require $k$ to equal 20, negative 30 and 10 simultaneously. A single bias change cannot do that.

**Flag misses.** The comparison `> 15` gives a true or false answer for each entry. An error exactly equal to 15 is allowed.

```python
import numpy as np

inputs = np.array([[35, 1], [45, 0], [55, 1]])
actual = np.array([820, 810, 1050])
predicted = inputs @ np.array([12, 80]) + 300
assert predicted.shape == actual.shape == (3,)
flag = np.abs(actual - predicted) > 15
assert flag.tolist() == [True, True, False]
```

The first and second apartments are flagged. Their absolute misses are 20 and 30 dollars. The third misses by only 10. An average describes a group. A tenant signs one lease.
