# Chapter 3 · Training, Validation, and Test Splits

*The Bridges to AI: From First Model to Modern Transformers*

**Stage 1 · Learning setup**

## 1. Why it matters in AI

A rent calculator misses by just 12 dollars a month on apartments it has supposedly never seen. A housing office tries it on a new building. The typical miss jumps to 150 dollars. Before changing the model, the team opens the records.

One apartment appeared as “Unit 4B” in March and “Apt. 4-B” in April. The first listing helped build the calculator. The second helped grade it. The team had kept the two **rows** separate and put the same **apartment** on both sides of the exam.

This opening case is fictional. The distinction it illustrates matters whenever one person, place or object can generate several records.

### A real housing dataset

In 2011, statistician Dean De Cock published a teaching dataset describing 2,930 residential property sales in Ames, Iowa, from 2006 through 2010. It includes sale prices, property characteristics and the month and year of sale. Consider two questions we could investigate with it.

- How well could we estimate the price of another sale drawn from the same five-year period?
- Using information available by the end of 2009, how well could we estimate prices for sales in 2010?

A random mixture of years could put some 2010 sales into the material we study before evaluating a 2008 sale. That may suit the first question. It would violate the time order of the second. These questions illustrate ways to use the Ames data. The original study describes the dataset and its use in teaching.

*Source · Dean De Cock (2011), “Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project,” Journal of Statistics Education, 19(3).*

### The promise behind a score

A **split** assigns records to different jobs. We will use one portion to learn adjustable numbers, a second to choose between alternatives, and a third to check the result after those decisions are fixed.

In Chapter 2 we set aside four playlists. Suppose we inspect their errors, rewrite our rules and use those same four playlists to proclaim victory. They have become part of our decision process. This chapter explains what evidence we still need.

We will work with small, invented rental records. By the end you will be able to write a split from scratch, prove what its score estimates under explicit assumptions, and diagnose two experiments with identical row counts that answer very different questions.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 What is one observation?

A **row** is one stored record. An **entity** is the object it describes. An **identifier**, or ID, is a value used to recognize a row or an entity. An apartment can have a permanent apartment ID and a different listing ID whenever it goes back on the market.

| Listing ID | Apartment ID | Area in square meters | Signed monthly rent in dollars |
|:--|:--|--:|--:|
| A1 | A | 40 | 780 |
| A2 | A | 40 | 820 |
| B1 | B | 60 | 1,080 |

We have three rows and two apartments. To estimate the rent of a new apartment, the number of distinct apartments matters. Repeating A’s measurements does not create a third apartment.

Recall the vocabulary from Chapter 1. A **feature** is information the prediction rule may use. A **label** is the recorded answer. A **parameter** is an adjustable setting. A **prediction** is the value produced by the fitted rule. The apartment ID can help us organize the experiment without ever becoming a feature.

### 2.2 A little set notation

A **set** is a collection of distinct objects. Order and repeated entries do not matter. Braces enclose its members. Let $U=\{\mathrm{A1},\mathrm{A2}\}$ and $V=\{\mathrm{A2},\mathrm{B1}\}$ be two sets of listing IDs.

| Expression | Read it as | Value in this example |
|:--|:--|:--|
| $\lvert U\rvert$ | Number of distinct members of $U$ | 2 |
| $U\cap V$ | Intersection, members in both | $\{\mathrm{A2}\}$ |
| $U\cup V$ | Union, members in either or both | $\{\mathrm{A1},\mathrm{A2},\mathrm{B1}\}$ |
| $U\setminus V$ | Members of $U$ absent from $V$ | $\{\mathrm{A1}\}$ |

The empty set $\varnothing$ has no members. Two sets are **disjoint** if their intersection is empty. The symbol $\in$ means “is a member of.” For example, $\mathrm{A1}\in U$.

Let $g(i)$ return the apartment ID of listing $i$. For a set of listings $S$, write $g(S)$ for the set of apartment IDs obtained by looking up all its members. Thus $g(U)=\{\mathrm A\}$ even though $U$ contains two rows.

> **Quick check.** The sets containing A1 alone and A2 alone share no listing ID. Apply $g$ to each. Their apartment sets now share A. This is the exact distinction we need to check in code.

<!-- page -->

### 2.3 Errors, averages and expectations

Let $y_i$ be the recorded monthly rent of listing $i$ and $\hat y_i$ the estimate. A hat marks a prediction. The **residual** is $e_i=y_i-\hat y_i$. Its sign tells us whether we estimated too low or too high.

A **loss** assigns a numerical cost to a prediction. Here we use the **absolute error** $\ell_i=|e_i|$, the distance from the estimate to the label in dollars. Vertical bars around a number mean its distance from zero. Around a set they mean the count of members.

For observed rents of 780 and 820 dollars and a prediction of 800 for both,

$$
\begin{aligned}
e_1&=780-800=-20, &\ell_1&=|-20|=20,\\
e_2&=820-800=20, &\ell_2&=|20|=20.
\end{aligned}
$$

The **mean absolute error**, or MAE, adds the absolute errors and divides by the number of records. For a nonempty set $S$ of rows we write

$$
\operatorname{MAE}(S)=\frac{1}{|S|}\sum_{i\in S}|y_i-\hat y_i|.
$$

The symbol $\sum_{i\in S}$ means “add one term for each row in the set.” Our two predictions give $(20+20)/2=20$ dollars. The signed residuals average to $(-20+20)/2=0$, hiding both misses.

### 2.4 Chance and what “on average” means

A **random variable** is a numerical outcome whose value we do not yet know. Its **expectation** is a probability-weighted average over the possible outcomes. Write $\mathbb E[Z]$ for the expectation of a random variable $Z$.

Suppose a future absolute error $Z$ is 10 dollars with probability $3/4$ and 50 dollars with probability $1/4$. Its expected value is

$$
\mathbb E[Z]=10\times\frac34+50\times\frac14
=\frac{30+50}{4}=\frac{80}{4}=20.
$$

A **sample mean** averages the observations actually drawn. A small sample can easily average 10 dollars even when the expectation is 20.

Two draws are **independent** when learning the outcome of one provides no information about the other. Two rents for one apartment may share a view, a landlord and a noisy heating system. Knowing one rent can help us guess the other. We must take this dependence seriously when deciding what to keep together.

<!-- page -->

## 3. Intuition — three sets of exam questions

Imagine you are learning to estimate the rent of an apartment from its floor plan. A teacher gives you three envelopes.

**Training.** The first envelope contains practice questions with answers. You can study them repeatedly. You use them to decide how many dollars to assign to each square meter.

**Validation.** The second envelope contains practice exams. You try an area-only rule and a rule that also considers parking. You compare their mistakes and settle on a rule. The answers in this envelope have influenced your choice, even if you never entered them into the formula for a weight.

**Test.** The last envelope contains the final exam. Before opening its answer key, you write down which rule you will use and what counts as an error. The result tells you how that fixed choice did on fresh questions.

![Training records fit candidates, validation records choose a candidate, and test records score the frozen choice.](figures/ch03-roles.svg)

*Figure 3.1 · Follow the decisions from left to right. An answer key becomes part of development as soon as it changes a decision.*

### A less obvious way to study the answers

Suppose a teacher never shows you the final questions. You can submit a rule and receive one number, its average error. You try 20 versions and keep the one with the lowest number. Did you use the exam answers?

Yes. A score is information. Each comparison helped determine which rule survived. The final exam has quietly become another practice exam. Section 5 will show how this can produce an optimistic score even when none of the rules is better.

The analogy has a second lesson. An exam with different question numbers can still copy a practice problem word for word. Rental listings for the same apartment can do the same thing. Keep both the **decision process** and the **actual cases** separate when the goal calls for it.

<!-- page -->

## 4. Formal definitions

### 4.1 The three jobs

A **dataset** is a collection of observations. Index the $n$ eligible rows by $I=\{1,2,\ldots,n\}$. We write $I_{\rm tr}$ for training indices, $I_{\rm va}$ for validation indices and $I_{\rm te}$ for test indices. A **partition** assigns each eligible row to exactly one set. That requires two conditions.

**Coverage.** Every eligible row appears somewhere.

$$
I_{\rm tr}\cup I_{\rm va}\cup I_{\rm te}=I.
$$

**Pairwise disjointness.** No row belongs to two sets.

$$
I_{\rm tr}\cap I_{\rm va}=\varnothing,\qquad
I_{\rm tr}\cap I_{\rm te}=\varnothing,\qquad
I_{\rm va}\cap I_{\rm te}=\varnothing.
$$

We require all three sets to contain observations for our three-way procedure. If some records are deliberately excluded, document them separately. The set $I$ then contains only eligible records.

A **candidate** is one proposed way of making predictions. Its **parameters** are learned during fitting. A **hyperparameter** is a setting of the learning procedure that we choose outside that fit. Choosing one shared rent adjustment or separate adjustments by parking status is an example of a model design choice.

| Set | What its labels can influence in our experiment |
|:--|:--|
| Training | Fitted parameters of every candidate |
| Validation | The choice among candidates |
| Test | The final reported error of the frozen choice |

**Freezing** means fixing all choices that affect the reported prediction, including how inputs are prepared, the fitted settings, the scoring rule and which records count. A **holdout** is data withheld from a specified step. Validation is held out from parameter fitting here. Test is held out from the entire development process.

A **split manifest** is a saved mapping from stable row IDs to their assigned roles. It lets two programs compare the same records even if the programs use different random number generators. A manifest for a forecasting task should also identify excluded rows and the cutoffs used to exclude them.

> **A practical test for a role.** If seeing a number can still change your choice of model, that number is serving a development role. Calling its source file “test” does not give it a different job.

<!-- page -->

### 4.2 Decide what needs to be new

**Deployment** is the setting in which people or systems use a model’s predictions. A **population** is the collection of possible cases we want our results to describe. **Generalization** is the ability to perform well on new cases from that population.

Ask which real-world unit must be new. A **group split** keeps all rows with the same group ID together. For previously unseen apartments, the three apartment-ID sets must be disjoint. For instance,

$$
g(I_{\rm tr})\cap g(I_{\rm te})=\varnothing.
$$

The same condition must hold for training against validation and validation against test. If the question is about unseen buildings, $g$ should return the building ID. Two distinct units across a hallway are different apartments but members of the same building.

### Four useful splitting strategies

**Random row split.** Randomly reorder the rows and assign blocks of the shuffled order to roles. This suits a task where individual rows are sufficiently independent and we want another draw from the same mixture. A **permutation** is a reordering that contains each original position exactly once.

**Stratified split.** A **stratum** is a category whose representation we want to preserve. For a task predicting whether a lease will be canceled, we might split canceled and uncanceled examples separately in similar proportions. This helps prevent a rare outcome from disappearing through chance. It cannot manufacture more rare examples.

**Group split.** Randomly assign distinct eligible group IDs to roles and then look up the role of every row. A split of 60 percent of apartments can contain far more or fewer than 60 percent of listings. Group sizes determine the row counts.

**Chronological split.** Fit on earlier records, choose on later records and evaluate on still later ones. The date the answer became available matters as much as the date of the prediction. A forecast for June cannot use a rent first recorded in July.

### What the percentage leaves out

A ratio such as 60/20/20 means 60 percent training, 20 percent validation and 20 percent test. It still leaves open what we are counting. Before specifying percentages, finish this sentence.

> At the moment we predict, we expect to see a new ______, and the information already available will be ______.

A future renewal for a known apartment and the first listing for an unfamiliar building need different experiments. A random split that preserves the ratio can be unsuitable for both.

<!-- page -->

### 4.3 Information boundaries

**Data leakage** occurs when information unavailable under the intended evaluation conditions affects fitting, selection or prediction. It can come from the target itself, from the future or from the particular records reserved for evaluation.

**Preprocessing** means preparing inputs for a model. A fixed conversion from square feet to square meters uses a known physical constant. A rule that replaces missing areas with the average observed area learns a value from data. That value must be fitted on training rows for our experiment. Apply the same stored value to validation and test rows.

For a forecasting task let $t_i$ be the time of prediction for row $i$ and $a_i$ the time its answer becomes available. A model frozen just before a cutoff $c$ may train on row $i$ only when both $t_i<c$ and $a_i<c$. The symbol $<$ means strictly earlier. In this chapter a label arriving on the cutoff date is too late for that freeze.

A **time window** is an interval of dates. We include the start date and exclude the end date. For example, $c_1\le t_i<c_2$ includes a prediction made on the first cutoff $c_1$ and excludes one made on the second cutoff $c_2$.

### 4.4 What the final number estimates

Let $f$ be the complete frozen prediction rule. A future feature vector is $\mathbf X$, and $Y$ is its associated rent. The **risk** of the rule is its expected loss for the intended population. Using monthly absolute error gives

$$
R(f)=\mathbb E\big[|Y-f(\mathbf X)|\big].
$$

We cannot usually observe every future apartment. On $m=|I_{\rm te}|$ test rows, with $m>0$, we estimate risk using

$$
\widehat R_{\rm te}(f)=\frac{1}{m}
\sum_{i\in I_{\rm te}}|y_i-f(\mathbf x_i)|.
$$

Here $\mathbf x_i$ and $y_i$ are a particular observed input and rent. The hat marks an estimate, and the subscript names the set used to compute it.

A **distribution** describes which cases and outcomes occur and with what probabilities. **Distribution shift** means those probabilities change. A test confined to one neighborhood may give a precise estimate for that neighborhood and a poor guide to another. No accounting rule about row IDs can fix a mismatch in the population itself.

<!-- page -->

## 5. Deriving what a split can tell us

### 5.1 From percentages to whole records

Let $N$ count the units we will assign. A unit can be a row or an entire group. Let $v$ be the desired validation fraction and $t$ the desired test fraction. The desired training fraction is $1-v-t$ because the three fractions must add to 1. Require $v>0$, $t>0$ and $v+t<1$.

We cannot place a fraction of an apartment in a set. The **floor** $\lfloor x\rfloor$ of a number $x$ is the greatest integer no larger than $x$. One transparent convention rounds the validation and test counts down, then gives the remainder to training.

$$
N_{\rm va}=\lfloor Nv\rfloor,\qquad
N_{\rm te}=\lfloor Nt\rfloor,\qquad
N_{\rm tr}=N-N_{\rm va}-N_{\rm te}.
$$

The subscripts refer to counts of the chosen units. Check coverage by substitution.

$$
\begin{aligned}
N_{\rm tr}+N_{\rm va}+N_{\rm te}
&=(N-N_{\rm va}-N_{\rm te})+N_{\rm va}+N_{\rm te}\\
&=N+(-N_{\rm va}+N_{\rm va})+(-N_{\rm te}+N_{\rm te})\\
&=N+0+0=N.
\end{aligned}
$$

With 17 apartments and desired fractions 60/20/20, $v=t=0.20$. Compute the two small sets first.

$$
\begin{aligned}
N_{\rm va}&=\lfloor17\times0.20\rfloor=\lfloor3.4\rfloor=3,\\
N_{\rm te}&=\lfloor17\times0.20\rfloor=3,\\
N_{\rm tr}&=17-3-3=11.
\end{aligned}
$$

The realized training fraction is $11/17$, about 64.7 percent. Rounding all three counts down independently would have given $10+3+3=16$, losing one apartment. Other rounding conventions are fine if they are stated and checked.

**What if a set is empty?** With four apartments, $\lfloor4\times0.20\rfloor=0$. No score can be averaged over zero test apartments. Choose meaningful whole counts explicitly, change the design, or collect more independent cases. Do not move one listing out of a training apartment just to fill an empty set.

Finally, row counts and group counts answer different questions. If the three test apartments have 2, 4 and 7 listings, then the test contains $2+4+7=13$ rows and only three distinct apartments.

<!-- page -->

### 5.2 Why a fresh test mean can estimate future error

Imagine development is over. Freeze the selected rule $f$. Draw $m$ test cases from the population for which we want to report risk, independently of the development process. Let $Z_i$ be the absolute error of the fixed rule on draw $i$. Suppose each draw has the same expected loss $R(f)$ and that this expectation is finite.

We will use **linearity of expectation**, the fact that the expectation of a sum is the sum of the expectations. Here is why, in a setting with finitely many possible outcomes. Let $j$ index possible worlds, each with probability $p_j$. In world $j$, two random variables $A$ and $B$ take values $a_j$ and $b_j$. Then

$$
\begin{aligned}
\mathbb E[A+B]
&=\sum_j p_j(a_j+b_j)\\
&=\sum_j(p_ja_j+p_jb_j)\\
&=\sum_jp_ja_j+\sum_jp_jb_j\\
&=\mathbb E[A]+\mathbb E[B].
\end{aligned}
$$

A fixed multiplier can also come outside the average. For a constant $c$,

$$
\mathbb E[cA]=\sum_jp_jca_j=c\sum_jp_ja_j=c\mathbb E[A].
$$

Apply these two rules repeatedly. Number the test observations from 1 to $m$ just for this calculation.

$$
\begin{aligned}
\mathbb E[\widehat R_{\rm te}(f)]
&=\mathbb E\left[\frac{Z_1+\cdots+Z_m}{m}\right]\\
&=\frac{1}{m}\mathbb E[Z_1+\cdots+Z_m]\\
&=\frac{1}{m}\big(\mathbb E[Z_1]+\cdots+\mathbb E[Z_m]\big)\\
&=\frac{1}{m}\underbrace{\big(R(f)+\cdots+R(f)\big)}_{m\text{ terms}}\\
&=\frac{mR(f)}{m}=R(f).
\end{aligned}
$$

An estimator whose expectation equals the quantity it targets is **unbiased**. This result concerns the average over hypothetical fresh tests. Any one test can still be lucky or unlucky.

**Which independence mattered?** We froze the model before drawing the test. That protects the assumption about each test loss having the target expectation. We did not multiply probabilities of different test rows in this derivation. Dependence *among* those rows matters enormously for precision, as the next page shows.

<!-- page -->

### 5.3 Why four times as many cases can halve the uncertainty

The **variance** of a random quantity is the expected square of its distance from its mean. Its **standard deviation** is the square root of that variance. A square root is the nonnegative number whose square gives the value under the root. The standard deviation of an estimator across repeated samples is called its **standard error**.

Suppose each loss $Z_i$ has mean $\mu$ (Greek mu) and finite variance $\sigma^2$ (sigma squared). The losses are now assumed independent of one another. Let $D_i=Z_i-\mu$ be the centered loss. From the definition of the mean,

$$
\mathbb E[D_i]=\mathbb E[Z_i]-\mu=\mu-\mu=0,\qquad
\mathbb E[D_i^2]=\sigma^2.
$$

For distinct indices $i$ and $j$, independence lets us factor the expectation of the product. To see why, let $a$ and $b$ range over the possible values of the two centered losses. Write $p_a$ and $q_b$ for their probabilities. Independence gives joint probability $p_aq_b$. In the finite case,

$$
\mathbb E[D_iD_j]
=\sum_a\sum_b abp_aq_b
=\left(\sum_a ap_a\right)\left(\sum_b bq_b\right)=0\times0=0.
$$

Let $\bar Z$ be the sample mean. Then $\bar Z-\mu=(D_1+\cdots+D_m)/m$. On squaring the sum, each pair of distinct terms occurs twice, once in each order. The notation $\sum_{i<j}$ counts each such pair once.

$$
\begin{aligned}
\operatorname{Var}(\bar Z)
&=\mathbb E[(\bar Z-\mu)^2]\\
&=\frac{1}{m^2}\mathbb E\left[\left(\sum_{i=1}^m D_i\right)^2\right]\\
&=\frac{1}{m^2}\left(\sum_{i=1}^m\mathbb E[D_i^2]
+2\sum_{i<j}\mathbb E[D_iD_j]\right)\\
&=\frac{m\sigma^2+0}{m^2}=\frac{\sigma^2}{m}.
\end{aligned}
$$

Taking the square root gives $\operatorname{SE}(\bar Z)=\sigma/\sqrt m$. Replacing $m$ by $4m$ gives $\sigma/\sqrt{4m}=\sigma/(2\sqrt m)$, half as much.

**Copying rows breaks the calculation.** If $Z_2$ is an exact copy of $Z_1$, then $(Z_1+Z_2)/2=(Z_1+Z_1)/2=Z_1$. The average has exactly the original uncertainty. The cross term above is now $\mathbb E[D_1^2]=\sigma^2$ instead of zero.

<!-- page -->

### 5.4 How often does a row split separate a pair?

Suppose every apartment has two listings. We randomly permute eight rows into four training slots, two validation slots and two test slots. Every ordering is equally likely. Focus on apartment A.

**Step 1. Place A1.** Its probability of landing in training is $4/8$. If it lands there, exactly three training slots remain among the seven available slots. The probability that A2 also lands in training is now $3/7$.

We multiply the probability of the first event by the probability of the second given the first. This follows by counting ordered pairs of slots. There are $8\times7$ possible ordered placements of A1 and A2, with $4\times3$ of them entirely in training.

$$
P(\text{both in training})=\frac48\times\frac37=\frac{12}{56}.
$$

**Step 2. Count all ways to stay together.** Two slots in each smaller set give

$$
\begin{aligned}
P(\text{both in validation})&=\frac28\times\frac17=\frac2{56},\\
P(\text{both in test})&=\frac28\times\frac17=\frac2{56}.
\end{aligned}
$$

The three possibilities are **mutually exclusive**, meaning that at most one can occur. Their probabilities add. Being separated is the remaining possibility.

$$
\begin{aligned}
P(\text{together})&=\frac{12+2+2}{56}=\frac{16}{56}=\frac27,\\
P(\text{separated})&=1-\frac27=\frac57.
\end{aligned}
$$

**Step 3. Ask a more specific question.** Given that A1 is in test, all four training slots are still among the seven remaining slots. The probability of A2 being in training is $4/7$. The other $3/7$ covers two validation slots and one remaining test slot.

These results answer different questions. The first asks whether **any** boundary divides a pair. The second asks whether a particular test listing has a training counterpart.

**Why not square the proportions?** Once we place A1, we remove a slot. The chance that A2 enters the same set changes. Multiplying $4/8$ by $4/8$ would describe a different procedure in which each assignment is independent and final set sizes can vary.

A group split that assigns both listings together makes the separation probability exactly zero. It enforces the property directly.

<!-- page -->

### 5.5 Why picking the best score changes its meaning

Here is a small experiment where choosing the best-looking model creates an advantage on paper. Two frozen candidates, A and B, both have true expected absolute error of 20 dollars. A small validation set gives each either 10 or 30 dollars of error, with equal probability. For this example assume the two scores vary independently.

For either candidate in isolation the expected score is

$$
\frac12\times10+\frac12\times30=5+15=20.
$$

Now keep the smaller score, breaking ties in favor of A. The function $\min$ selects the smaller of its arguments. Each pair of scores has probability $(1/2)(1/2)=1/4$ by the independence assumption.

| A score | B score | Choice | Score of the chosen candidate |
|--:|--:|:--|--:|
| 10 | 10 | A | 10 |
| 10 | 30 | A | 10 |
| 30 | 10 | B | 10 |
| 30 | 30 | A | 30 |

Let $V_A$ and $V_B$ be the two validation scores. Average the last column over all four possibilities.

$$
\begin{aligned}
\mathbb E[\min(V_A,V_B)]
&=\frac14(10)+\frac14(10)+\frac14(10)+\frac14(30)\\
&=\frac{10+10+10+30}{4}\\
&=\frac{60}{4}=15.
\end{aligned}
$$

Neither candidate has true expected error 15. Whichever one wins still has true expected error 20. Reusing the winning validation score as our final estimate makes the error look $20-15=5$ dollars smaller on average. This is **selection bias** in the reported score.

**Why a new test helps.** Imagine drawing a fresh test after every row of the table. In row 1 we evaluate A and expect 20. In row 2 we evaluate A and expect 20. In row 3 we evaluate B and expect 20. In row 4 we evaluate A and expect 20. The average of those four expectations is $(20+20+20+20)/4=20$.

Real candidates evaluated on the same cases often make similar mistakes. Our independence assumption makes this example easy to enumerate. It is not a universal formula for the size of the bias. If both scores were always identical, taking the smaller would leave the original score unchanged.

> **A change of role.** Reading the test score, adjusting the model and keeping whichever version scores best reproduces the very selection step we just analyzed.

<!-- page -->

### 5.6 One vote per listing or one vote per apartment?

A group split keeps apartments separate across sets. It still leaves a decision about how to weight their errors inside a set.

Suppose the test set contains $G$ distinct apartments. Number them $j=1,\ldots,G$. Apartment $j$ has $m_j$ listings, each with absolute error $\ell_{ji}$, where $i$ is the position within that apartment. Its mean error is

$$
L_j=\frac{1}{m_j}\sum_{i=1}^{m_j}\ell_{ji}.
$$

Multiplying by $m_j$ gives $\sum_{i=1}^{m_j}\ell_{ji}=m_j L_j$. Let $M=m_1+\cdots+m_G$ be the total number of listings. When each listing has one vote, the score is

$$
\begin{aligned}
L_{\text{listing}}
&=\frac{1}{M}\sum_{j=1}^G\sum_{i=1}^{m_j}\ell_{ji}\\
&=\frac{1}{M}\sum_{j=1}^G m_j L_j\\
&=\sum_{j=1}^G \frac{m_j}{M} L_j.
\end{aligned}
$$

Thus the weight on an apartment is its fraction of the listings. To give each apartment one vote, average the apartment means instead.

$$
L_{\text{apartment}}=\frac{1}{G}\sum_{j=1}^G L_j.
$$

**Two apartments, four records.** Three listings of apartment P have absolute errors 5, 10 and 15. The one listing of Q has error 50. Their within-apartment averages are $L_P=(5+10+15)/3=10$ and $L_Q=50/1=50$.

$$
\begin{aligned}
L_{\text{listing}}&=\frac{3\times10+1\times50}{4}=\frac{80}{4}=20,\\
L_{\text{apartment}}&=\frac{10+50}{2}=\frac{60}{2}=30.
\end{aligned}
$$

The first score answers the question for a listing drawn uniformly, meaning every listing is equally likely. The second answers it for an apartment drawn uniformly, followed by an equally likely listing of that apartment. If every apartment contributes the same number of listings, both formulas give the same score.

Choose the weighting before looking at the test results. An office that processes every listing may care about total workload. An office serving one household per apartment may want each apartment to count equally. The difference comes from the use of the prediction.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy — split ten independent cases

Assume each of ten records describes a different apartment and the target is another apartment from the same market period. Use row IDs 0 through 9 to match Python. We want six training rows, two validation rows and two test rows.

**Step 1. Count.** With $N=10$ and $v=t=0.20$ the validation and test sizes are both $\lfloor10(0.20)\rfloor=2$. Training gets $10-2-2=6$.

**Step 2. Use one shuffled order.** Suppose our permutation is

$$
[4,0,1,7,8,6,2,9,5,3].
$$

Read the first six positions, then the next two, then the remainder.

| Role | IDs in the order drawn | Count |
|:--|:--|--:|
| Training | 4, 0, 1, 7, 8, 6 | 6 |
| Validation | 2, 9 | 2 |
| Test | 5, 3 | 2 |

**Step 3. Audit.** The concatenated list has ten entries. Sorting gives $[0,1,2,3,4,5,6,7,8,9]$, exactly the original IDs. This checks for missing and repeated rows at the same time. Since each apartment has only one row in this example, the apartment IDs must also be disjoint.

### What if rare outcomes matter?

Suppose the task changes to predicting cancellation. Exactly two of the ten rental agreements, IDs 1 and 8, were canceled. In our permutation both are in training. A system that always predicts “no cancellation” makes zero mistakes on validation and test. That gives us no evidence about its ability to recognize a cancellation.

Could stratifying fix this? There are only two canceled records. Giving one to each of three sets requires at least three distinct canceled records. We have a shortage of examples, regardless of the shuffle.

For comparison, suppose we have 50 distinct apartments with ten canceled agreements and 40 completed agreements. A 60/20/20 split inside each class gives

$$
\begin{aligned}
\text{Canceled:}\quad &(10\times0.6,\ 10\times0.2,\ 10\times0.2)=(6,2,2),\\
\text{Completed:}\quad &(40\times0.6,\ 40\times0.2,\ 40\times0.2)=(24,8,8).
\end{aligned}
$$

The totals are $6+24=30$, $2+8=10$ and $2+8=10$. Each set contains 20 percent cancellations. Even here the test contains only two canceled agreements, so one additional miss would lower the percentage of cancellations caught by 50 percentage points.

<!-- page -->

### Example 2 · Medium — eight listings, four apartments

Our target is rent for an apartment the model has never encountered. Apartments A, B, C and D each appear twice. A listing’s letter identifies the apartment. The digit distinguishes its two appearances.

A colleague offers two assignments. Both have four training listings, two validation listings and two test listings. Which one lets us make the intended claim?

![A row split divides each pair of listings across sets. A group split assigns both listings for each apartment to a single set.](figures/ch03-groups.svg)

*Figure 3.2 · The counts stay at 4, 2 and 2. Follow the letters to see which apartments cross a boundary.*

**Audit the upper assignment.** The training apartment set is $\{\mathrm A,\mathrm B,\mathrm C,\mathrm D\}$. The validation set contains A and B. The test set contains C and D.

$$
\begin{aligned}
g(I_{\rm tr})\cap g(I_{\rm va})&=\{\mathrm A,\mathrm B\},\\
g(I_{\rm tr})\cap g(I_{\rm te})&=\{\mathrm C,\mathrm D\},\\
g(I_{\rm va})\cap g(I_{\rm te})&=\varnothing.
\end{aligned}
$$

Both test apartments have training counterparts. The number of test listings from new apartments is $2-2=0$. Even perfect test performance here cannot demonstrate success on the requested population.

**Audit the lower assignment.** Training contains A and B, validation contains C, and test contains D. The apartment sets are now pairwise disjoint. We have two training apartments, one validation apartment and one test apartment.

**Is deleting the ID column enough?** No. Repeated rows can share a floor area, a location, photographs and distinctive wording. A flexible rule may recognize the property through those features. Use the ID to enforce the boundary before deciding which features belong in the model.

<!-- page -->

### Example 3 · Hard — fit two rules and choose one fairly

Use the lower assignment in Figure 3.2. We will keep a fixed monthly rate of 12 dollars per square meter, chosen before opening any of the labels. A model can then learn an **offset**, a number added to the area contribution.

- **Shared rule.** Fit one offset for every apartment.
- **Parking rule.** Fit one offset for apartments without parking and another for apartments with parking.

For each rule we fit offsets using the training data. Choose the lower validation MAE. If there is a tie, choose the simpler shared rule. For this experiment we will keep the fitted parameters unchanged after selection.

**Step 1. Open only the training labels.** Let $x_i$ denote floor area, $p_i$ the parking indicator (1 for included and 0 otherwise), and $d_i=y_i-12x_i$ the amount left after subtracting the fixed area contribution.

| ID | Area $x_i$ | Parking $p_i$ | Rent $y_i$ | Area part $12x_i$ | Offset observed $d_i$ |
|:--|--:|--:|--:|--:|--:|
| A1 | 40 | 0 | 780 | 480 | 300 |
| A2 | 40 | 0 | 820 | 480 | 340 |
| B1 | 60 | 1 | 1,080 | 720 | 360 |
| B2 | 60 | 1 | 1,120 | 720 | 400 |

**Step 2. Fit the offsets.** For an offset $b$, the squared rent error is

$$
\big[y_i-(12x_i+b)\big]^2=\big[(y_i-12x_i)-b\big]^2=(d_i-b)^2.
$$

Chapter 2 showed that the mean minimizes a sum of squared distances. To recall why, write $\bar d$ for the average of the $m$ offsets in a group. Expanding around $\bar d$ gives

$$
\begin{aligned}
\sum_i(d_i-b)^2
&=\sum_i\big[(d_i-\bar d)+(\bar d-b)\big]^2\\
&=\sum_i(d_i-\bar d)^2+2(\bar d-b)\sum_i(d_i-\bar d)+m(\bar d-b)^2\\
&=\sum_i(d_i-\bar d)^2+m(\bar d-b)^2.
\end{aligned}
$$

The middle term vanished because $\sum_i(d_i-\bar d)=m\bar d-m\bar d=0$. Only the final square depends on $b$. Its smallest value is zero at $b=\bar d$.

We use squared error for the fit and absolute error to select a rule. They serve different jobs. The latter gives the office a measure in monthly dollars. Chapter 6 studies what happens when we change the fitting loss itself.

<!-- page -->

### Example 3 continued · Use validation to make a decision

Call the shared offset $b_{\rm all}$ and the two parking offsets $b_0$ and $b_1$. Compute them from A and B alone.

$$
\begin{aligned}
b_{\rm all}&=(300+340+360+400)/4=1400/4=350,\\
b_0&=(300+340)/2=640/2=320,\\
b_1&=(360+400)/2=760/2=380.
\end{aligned}
$$

**Step 3. Predict C.** Both validation rows have area 50 and no parking. Their common area contribution is $12\times50=600$. The two rules give

$$
\begin{aligned}
\hat y_{\rm shared}&=600+350=950,\\
\hat y_{\rm parking}&=600+b_0=600+320=920.
\end{aligned}
$$

Now uncover the validation labels. C1 signed for 920 dollars and C2 signed for 940.

| Listing | Signed rent | Absolute error, shared | Absolute error, parking |
|:--|--:|--:|--:|
| C1 | 920 | $\lvert 920-950\rvert=30$ | $\lvert 920-920\rvert=0$ |
| C2 | 940 | $\lvert 940-950\rvert=10$ | $\lvert 940-920\rvert=20$ |

**Step 4. Compare the validation scores.**

$$
\begin{aligned}
\operatorname{MAE}_{\rm va}(\text{shared})&=(30+10)/2=40/2=20,\\
\operatorname{MAE}_{\rm va}(\text{parking})&=(0+20)/2=20/2=10.
\end{aligned}
$$

The parking rule wins because 10 is smaller than 20. The second listing alone favored the shared rule. Using the declared average keeps us from choosing whichever row supports a preferred story.

**Step 5. Freeze the procedure.** Write down the rule before viewing D’s rents. For area $x$ and parking flag $p$ the chosen formula is

$$
\hat y=12x+320+(380-320)p=12x+320+60p.
$$

The 60-dollar difference came from two training apartments. Apartment B may also have had a better view than A. The calculation does not isolate the effect of installing parking. Moreover, C had no parking, so validation never exercised the $b_1$ branch. We will keep that limitation beside the final result.

<!-- page -->

### Example 3 continued · Open the test envelope

**Step 6. Predict D before seeing the labels.** Both D listings describe 55 square meters with parking. The chosen formula gives

$$
\begin{aligned}
\hat y_{\mathrm{D1}}=\hat y_{\mathrm{D2}}
&=12\times55+320+60\times1\\
&=660+320+60\\
&=1{,}040.
\end{aligned}
$$

**Step 7. Score the frozen rule.** D1 rented for 1,020 dollars and D2 for 1,080. Keep both signs until we compute the absolute errors.

$$
\begin{aligned}
e_{\mathrm{D1}}&=1020-1040=-20,\\
e_{\mathrm{D2}}&=1080-1040=40,\\
\operatorname{MAE}_{\rm te}&=\frac{|-20|+|40|}{2}
=\frac{20+40}{2}=\frac{60}{2}=30.
\end{aligned}
$$

> **A defensible report.** The parking rule had a validation MAE of 10 dollars on two listings of apartment C. After fixing the rule, we measured a test MAE of 30 dollars per month on two listings of one previously unseen apartment, D. That apartment included parking. The sample is too small to estimate variation across apartments.

### Why does validation look better?

We selected a rule that worked well on C. D is a different apartment with a different parking status. The two scores are based on very little evidence. The gap of $30-10=20$ dollars does not reveal how much came from choosing on validation, which apartments happened to be drawn, or a mismatch in the types of properties.

**Could we fit again using training and validation together?** Yes, if that procedure is planned before test evaluation. For example, select the model family, then recompute every data-dependent quantity on A, B and C and freeze the resulting model. That would be a different procedure from the one we just evaluated. Do not run it on D now to see which test number is nicer.

**What if the test uncovers a bug?** Repair the bug. Document what the test revealed and which decisions changed. If the test influenced the repair, reserve fresh independent cases for the next final assessment or clearly label the reused result as exploratory.

<!-- page -->

### Example 4 · Hard — when a signed rent arrives late

Change the goal to predicting June listings. We plan to fit just before April 1, choose a rule just before June 1 and score June predictions after their leases are available. For now a previously known apartment may return. We will impose an additional new-apartment condition on the next page.

There are two clocks. The **prediction date** is when a listing first needs an estimate. The **label date** is when the signed rent becomes available. We assume the lease is entered immediately on signing.

![A February listing is usable for training. A March 25 listing signed April 6 misses the April 1 cutoff. An April 15 listing signed May 2 is eligible for validation.](figures/ch03-timeline.svg)

*Figure 3.3 · The start of a line fixes the prediction window. Its endpoint tells us when the answer can influence a decision.*

**Case A.** Listed February 5, signed February 20. Both dates precede April 1. The example can help fit the candidate models.

**Case B.** Listed March 25, signed April 6. The features existed before April 1, but the answer did not. Exclude it from the April 1 fit. We also exclude it from validation because its required prediction date lies outside the April–May window. Moving its prediction forward to April 6 would silently change the question.

**Case C.** Listed April 15, signed May 2. The model fitted before April 1 can predict on April 15. We can compare the result with its label before June 1, so the example can inform selection.

**Case D.** Listed June 28, signed July 12. The prediction belongs to June. Its label may be used to score the frozen model after July 12. It could not have helped choose that model before June 1.

A late answer is not a zero-dollar lease. If answers are still outstanding at reporting time, describe how many are missing. Fast signings might differ from slow ones. An early score on completed leases alone may describe a narrower population than intended.

<!-- page -->

### Example 5 · Hard — combine the clock with apartment identity

The office now wants June predictions only for apartments whose **first recorded listing** occurs in June. A unit listed earlier is ineligible even if that older listing never contributed a training label. We must check the raw listing history as well as the fitted model’s inputs.

Assume the history below is complete from January 1 and each row has a different listing ID. This is a new example. Repeated letters in the apartment column refer to the same unit.

| Row | Apartment | Listed | Label available | Decision |
|:--|:--|:--|:--|:--|
| 1 | P | Feb 5 | Feb 20 | Train |
| 2 | Q | Mar 25 | Apr 6 | Exclude, late label |
| 3 | R | Apr 15 | May 2 | Validate |
| 4 | P | May 3 | May 18 | Exclude, known apartment |
| 5 | S | May 26 | Jun 8 | Exclude, late label |
| 6 | Q | Jun 2 | Jun 15 | Exclude, known apartment |
| 7 | T | Jun 8 | Jun 24 | Test |
| 8 | T | Jun 28 | Jul 12 | Test |

**Step 1. Establish first appearance.** The earliest listing dates are February 5 for P, March 25 for Q, April 15 for R, May 26 for S and June 8 for T. Compute these dates before filtering out records with delayed labels.

**Step 2. Require a new apartment in the later windows.** Validation uses apartments first recorded in April or May. That excludes row 4 because P appeared in February. Test uses apartments first recorded in June. Row 6 fails because Q already appeared in March. Deleting row 2 before looking up first appearances would have concealed this fact.

**Step 3. Respect label cutoffs.** Q’s March label missed the training cutoff. S’s May label missed the selection cutoff. We score after July 12, when both test labels are available.

The resulting index sets are

$$
I_{\rm tr}=\{1\},\quad I_{\rm va}=\{3\},\quad
I_{\rm te}=\{7,8\},\quad I_{\rm excluded}=\{2,4,5,6\}.
$$

The counts add to $1+1+2+4=8$. The eligible apartment sets are $\{\mathrm P\}$, $\{\mathrm R\}$ and $\{\mathrm T\}$.

Both T rows count because our target is **all June listings of apartments first seen that month**. If the office meant **only the very first listing per apartment**, row 8 would also be excluded. Write that distinction down before running the split.

<!-- page -->

## 7. Python — split, audit, fit and evaluate

### 7.1 NumPy from scratch · Assign the units

Run Section 7 in order in one notebook or Python file. Use Python 3.10 or later with NumPy and PyTorch. In a fresh environment the terminal command `python -m pip install numpy torch` installs both libraries. Tested on a CPU with Python 3.12.14, NumPy 2.3.5 and PyTorch 2.16.0.

A **seed** is an input that initializes a random number generator. An unchanged generator, seed and input order can reproduce a permutation. A seed alone cannot reconstruct a dataset whose rows have changed.

Supply one ID per **distinct unit**. Python’s `Fraction` reads decimal strings exactly. For example, `0.29` becomes 29/100, avoiding the small rounding error that can turn `int(100 * 0.29)` into 28. For positive fractions, `int` implements the floor rule. The slice `order[:a]` stops just before index `a`. The next slice starts exactly there.

```python
from fractions import Fraction
import numpy as np

def split_units(units, v, t, seed):
    v, t = Fraction(str(v)), Fraction(str(t))
    u = np.asarray(units)
    if u.ndim != 1 or np.unique(u).size != u.size:
        raise ValueError("Supply each unit ID exactly once")
    if not (v > 0 and t > 0 and v + t < 1):
        raise ValueError("Invalid split fractions")
    n = len(u)
    nv, nt = int(n * v), int(n * t)
    a = n - nv - nt
    b = a + nv
    if min(a, nv, nt) == 0:
        raise ValueError("At least one set would be empty")
    order = np.random.default_rng(seed).permutation(u)
    return order[:a], order[a:b], order[b:]

parts = split_units(np.arange(10), 0.20, 0.20, seed=17)
print([part.tolist() for part in parts])
np.testing.assert_array_equal(
    np.sort(np.concatenate(parts)), np.arange(10)
)
```

Output in the tested environment

```text
[[4, 0, 1, 7, 8, 6], [2, 9], [5, 3]]
```

The method `np.unique` returns distinct values. The function `np.arange(10)` makes the integers from 0 through 9. The last check joins the three blocks, sorts them and compares the result with the complete original list.

We shuffled once. Three separate calls that each sample from the full list can easily choose the same ID twice. Slicing one permutation makes that impossible when the input IDs are unique.

<!-- page -->

### 7.2 NumPy · Split apartments and audit the result

The following arrays all share the same row order. Keep the listing ID for reporting and the apartment ID for grouping. The function `np.isin` marks entries that belong to a given set. The function `np.flatnonzero` returns the positions of true entries in our one-dimensional arrays.

```python
listing = np.array(["A1", "A2", "B1", "B2", "C1", "C2", "D1", "D2"])
apt = np.array(list("AABBCCDD"))
area = np.array([40, 40, 60, 60, 50, 50, 55, 55], dtype=float)
parking = np.array([0, 0, 1, 1, 0, 0, 1, 1])
rent = np.array([780, 820, 1080, 1120, 920, 940, 1020, 1080], float)

def rows_for(groups, blocks):
    return tuple(np.flatnonzero(np.isin(groups, b)) for b in blocks)

def audit(groups, rows):
    if len(rows) != 3 or any(len(r) == 0 for r in rows):
        raise ValueError("Need three nonempty sets")
    used = np.concatenate(rows)
    if not np.array_equal(np.sort(used), np.arange(len(groups))):
        raise ValueError("Missing, invalid or repeated row")
    tr, va, te = (set(groups[r].tolist()) for r in rows)
    if (tr & va) or (tr & te) or (va & te):
        raise ValueError("An apartment crosses a boundary")

random_ids = split_units(np.unique(apt), 0.25, 0.25, seed=17)
audit(apt, rows_for(apt, random_ids))

# Use the fixed assignment from Figure 3.2 for the hand comparison.
blocks = (["A", "B"], ["C"], ["D"])
rows = rows_for(apt, blocks)
audit(apt, rows)
tr, va, te = rows
print([listing[r].tolist() for r in rows])
```

Expected output

```text
[['A1', 'A2', 'B1', 'B2'], ['C1', 'C2'], ['D1', 'D2']]
```

Here `&` takes the intersection of Python sets. A nonempty intersection makes the condition true. The first call demonstrates a random split of four unique IDs. We use the separate, predefined example assignment for the numerical lesson. We have not compared scores from several seeds to choose a convenient one.

<!-- page -->

### 7.3 NumPy · Try a broken split before fitting

A useful audit should fail for a known bad example. Construct the upper row of Figure 3.2 using Python positions. The first appearances of A, B, C and D occur at positions 0, 2, 4 and 6.

```python
bad = (np.array([0, 2, 4, 6]), np.array([1, 3]), np.array([5, 7]))
try:
    audit(apt, bad)
except ValueError as error:
    assert str(error) == "An apartment crosses a boundary"
    print(error)
else:
    raise AssertionError("The audit missed a repeated apartment")
```

The expected message is `An apartment crosses a boundary`. All eight row numbers appear exactly once, so the first coverage test passes. The second check compares apartment identities and catches the leak.

### 7.4 NumPy · Learn from the training rows only

Pass only the training slices into the fitting function. It returns a two-row table. Row 0 describes the shared rule, so both parking columns contain the same number. Row 1 holds the two separately fitted offsets. The columns correspond to parking indicators 0 and 1.

```python
def fit_np(x, p, y):
    if x.shape != p.shape or p.shape != y.shape or x.ndim != 1:
        raise ValueError("Inputs must be aligned vectors")
    if not np.array_equal(np.unique(p), [0, 1]):
        raise ValueError("Need training examples of both parking types")
    delta = y - 12.0 * x
    shared = delta.mean()
    return np.array([[shared, shared],
                     [delta[p == 0].mean(), delta[p == 1].mean()]])

offsets = fit_np(area[tr], parking[tr], rent[tr])
np.testing.assert_allclose(offsets, [[350, 350], [320, 380]])
print(offsets.tolist())
```

Expected output

```text
[[350.0, 350.0], [320.0, 380.0]]
```

**Why check both parking types?** It is possible to allocate whole apartments correctly and give training only apartments without parking. The shared offset could still be computed, but the second candidate would lack a fitted parking offset. Decide how to handle that before comparing candidates. This demonstration stops with an explicit error.

<!-- page -->

### 7.5 NumPy · Choose on C, report on D

For validation we want one prediction for each combination of candidate and validation row. Selecting `offsets[:, parking[va]]` takes all candidate rows and looks up the appropriate parking column for every validation listing. The result has shape `(2, 2)` here, with candidates down the rows and examples across the columns.

```python
def choose_np(table, x, p, y):
    if not np.isin(p, [0, 1]).all():
        raise ValueError("Unknown parking indicator")
    estimates = 12.0 * x[None, :] + table[:, p]
    assert estimates.shape == (len(table), len(y))
    losses = np.abs(y[None, :] - estimates)
    scores = losses.mean(axis=1)
    return int(scores.argmin()), scores

winner, scores = choose_np(offsets, area[va], parking[va], rent[va])
np.testing.assert_allclose(scores, [20, 10])
assert winner == 1
frozen = offsets[winner].copy()
print(scores.tolist(), winner)
```

The output is `[20.0, 10.0] 1`. The expression `x[None, :]` gives one row of areas. NumPy reuses that row for both candidates, a shape rule called **broadcasting**. Averaging with `axis=1` collapses the example columns, leaving one score per candidate. The method `argmin()` returns the index of the first minimum, so a tie would favor row 0 as planned.

For test, the function needs only one pair of frozen offsets. Its inputs contain no signed rents.

```python
def predict_np(pair, x, p):
    if not np.isin(p, [0, 1]).all():
        raise ValueError("Unknown parking indicator")
    return 12.0 * x + pair[p]

test_pred = predict_np(frozen, area[te], parking[te])
assert test_pred.shape == rent[te].shape
test_mae = np.abs(rent[te] - test_pred).mean()
np.testing.assert_allclose(test_pred, [1040, 1040])
assert test_mae == 30
print(test_pred.tolist(), test_mae)
```

Expected output

```text
[1040.0, 1040.0] 30.0
```

Repeat runs that check the same locked arithmetic are useful. Using those runs to search for a different winner would change the role of D.

<!-- page -->

### 7.6 NumPy · Enforce two clocks and first appearance

Use the eight records in Example 5. A NumPy date with format `datetime64[D]` stores a calendar date with day precision. The helper below uses 2025 as an illustrative year. The entries are month-day strings. Assume every label has arrived by the time we score the June set.

```python
def dates(values):
    return np.array(["2025-" + v for v in values], "datetime64[D]")

units = np.array(list("PQRPSQTT"))
listed = dates(["02-05", "03-25", "04-15", "05-03",
                "05-26", "06-02", "06-08", "06-28"])
signed = dates(["02-20", "04-06", "05-02", "05-18",
                "06-08", "06-15", "06-24", "07-12"])
jan, apr, jun, jul = dates(["01-01", "04-01", "06-01", "07-01"])
assert (signed >= listed).all()

first = np.array([listed[units == u].min() for u in units])
train = (listed >= jan) & (listed < apr) & (signed < apr)
valid = (first >= apr) & (listed < jun) & (signed < jun)
test = (first >= jun) & (listed < jul)
flags = np.stack([train, valid, test])
assert (flags.sum(axis=0) <= 1).all()
excluded = ~flags.any(axis=0)
calendar = [np.flatnonzero(f) + 1 for f in [*flags, excluded]]
print([idx.tolist() for idx in calendar])
assert [idx.tolist() for idx in calendar] == [
    [1], [3], [7, 8], [2, 4, 5, 6]
]
```

The month windows are enforced by comparisons. For each row the first appearance is at or before the listing date. Thus `first >= jun` already guarantees `listed >= jun`. The upper bound `listed < jul` excludes July listings.

The expression `units == u` is a **mask**, a true-or-false selection for one apartment. Here `&` means both conditions must hold element by element. The operator `~` reverses true and false. The star in `[*flags, excluded]` expands the three role masks into a list and appends the fourth. Adding 1 to each selected position restores the row numbers printed in the book.

This short first-date calculation scans the table once per row. For a large file, compute the minimum date once per apartment and look it up by ID. Include older history if it is relevant. “First recorded” only reaches as far back as the records you have.

<!-- page -->

### 7.7 PyTorch · Rebuild the same split independently

A **tensor** is PyTorch’s container for numerical arrays. Use `torch.long` for integer positions and `torch.float64` for rents and areas. The familiar operation `torch.tensor` makes a tensor from the supplied numbers.

Assign numeric codes 0, 1, 2 and 3 to A, B, C and D. The code reflects the letter, with no implied numerical relationship. A one-dimensional tensor of group codes lets us reconstruct the same assignment without copying the NumPy row positions into the learner.

```python
import torch

dtype = torch.float64
code = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
tx = torch.tensor([40, 40, 60, 60, 50, 50, 55, 55], dtype=dtype)
tp = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1], dtype=torch.long)
ty = torch.tensor([780, 820, 1080, 1120, 920, 940, 1020, 1080],
                  dtype=dtype)

def torch_rows(group, assignment):
    result = []
    for ids in assignment:
        keep = torch.isin(group, torch.tensor(ids))
        result.append(torch.where(keep)[0])
    return tuple(result)

ttr, tva, tte = torch_rows(code, ([0, 1], [2], [3]))
joined = torch.cat([ttr, tva, tte])
assert torch.equal(joined.sort().values, torch.arange(len(code)))
for a, b in [(ttr, tva), (ttr, tte), (tva, tte)]:
    assert not torch.isin(code[a], code[b]).any()
for tensor_idx, array_idx in zip((ttr, tva, tte), rows, strict=True):
    assert tensor_idx.tolist() == array_idx.tolist()
```

The one-argument form `torch.where(keep)` returns a tuple of positions, one tensor per dimension. Our mask has one dimension, so we take element 0. The function `torch.cat` joins the index vectors. The method `sort()` returns sorted values and the original positions. We need only the values.

**Why use the same assignment?** Using seed 17 in two libraries need not give the same permutation. If a comparison changes the validation apartment as well as the code, a different result has two possible explanations. Preserve one manifest and compare the implementations on the same cases.

<!-- page -->

### 7.8 PyTorch · Fit, choose and score

The training vector below contains one observed offset per training listing. The method `repeat(2)` gives the shared mean one entry in each parking column. The function `torch.stack` builds a new dimension from the supplied tensors.

```python
def fit_torch(x, p, y):
    if x.shape != p.shape or p.shape != y.shape or x.ndim != 1:
        raise ValueError("Inputs must be aligned vectors")
    if torch.unique(p).tolist() != [0, 1]:
        raise ValueError("Need both parking types")
    d = y - 12.0 * x
    shared = d.mean().repeat(2)
    separate = torch.stack([d[p == 0].mean(), d[p == 1].mean()])
    return torch.stack([shared, separate])

table = fit_torch(tx[ttr], tp[ttr], ty[ttr])
torch.testing.assert_close(table, torch.from_numpy(offsets))

val_pred = 12.0 * tx[tva][None, :] + table[:, tp[tva]]
val_mae = (ty[tva][None, :] - val_pred).abs().mean(dim=1)
index = val_mae.argmin().item()
torch.testing.assert_close(val_mae, torch.from_numpy(scores))
assert index == winner

locked = table[index].clone()
final_pred = 12.0 * tx[tte] + locked[tp[tte]]
assert final_pred.shape == ty[tte].shape
final_mae = (ty[tte] - final_pred).abs().mean()
torch.testing.assert_close(final_pred, torch.from_numpy(test_pred))
assert final_mae.item() == test_mae == 30
print(val_mae.tolist(), index, final_mae.item())
```

Expected output

```text
[20.0, 10.0] 1 30.0
```

The method `abs()` takes absolute values. The argument `dim=1` averages over the example columns. The method `item()` returns a Python number from a tensor containing one value. The method `clone()` copies the selected row into its own storage.

Both implementations used the same three roles and reached the same decision. Their agreement checks the arithmetic. It cannot add a second independent test apartment. That requires additional observations.

<!-- page -->

### 7.9 PyTorch · Translate the calendar audit

PyTorch can compare whole numbers representing days. Convert the dates from Section 7.6 to counts of days from January 1. For example, January 1 itself becomes 0. Subtracting the same fixed origin from every date preserves their ordering.

```python
def day_numbers(values):
    return torch.from_numpy((values - jan).astype(np.int64))

day = day_numbers(listed)
label_day = day_numbers(signed)
start, cut1, cut2, stop = day_numbers(np.array([jan, apr, jun, jul]))
# P, Q, R, S and T receive codes 0 through 4 in order.
unit_code = torch.tensor([0, 1, 2, 0, 3, 1, 4, 4])
earliest = torch.stack([day[unit_code == u].min() for u in unit_code])

tf = (day >= start) & (day < cut1) & (label_day < cut1)
vf = (earliest >= cut1) & (day < cut2) & (label_day < cut2)
ef = (earliest >= cut2) & (day < stop)
used = torch.stack([tf, vf, ef])
assert (used.sum(dim=0) <= 1).all()
held_out_of_study = ~used.any(dim=0)
for flag, expected in zip(
    (tf, vf, ef, held_out_of_study), calendar, strict=True
):
    actual = torch.where(flag)[0] + 1
    assert actual.tolist() == expected.tolist()

for a, b in [(tf, vf), (tf, ef), (vf, ef)]:
    assert not torch.isin(unit_code[a], unit_code[b]).any()
print((torch.where(ef)[0] + 1).tolist())
```

The printed test rows are `[7, 8]`. The final loop checks apartment separation directly. Even a program that assigns each row only once could still fail that test.

### A small change to try

Imagine that row 2 was signed on March 31. It would move into training. Its apartment Q would still have its first listing in March. Row 6 would remain ineligible for the June group. Now imagine that the label arrived exactly on April 1. By the strict boundary convention it would again be excluded.

Changing the label date can change training eligibility. It cannot change when an apartment first appeared. The two dates have distinct responsibilities in both implementations.

<!-- page -->

## 8. Common mistakes

### Fitting a transformation on all the records

Suppose a missing training area is filled using the average area. The two observed training areas are 40 and 60. The test contains one area of 200. The permitted training average is $(40+60)/2=50$. Using the combined average gives $(40+60+200)/3=100$. The missing training entry has doubled solely because of an observation reserved for evaluation.

This can happen before any model is fitted. Learn imputation values, meaning replacements for missing entries, on training rows. The same principle applies to **standardization**, which subtracts a fitted mean and divides by a fitted standard deviation. Store those quantities with the model. Reuse them when preparing new inputs.

### Trusting the printed ID too much

A building manager writes “4-B” while a broker writes “4B.” These can be two names for one unit. A group check over the raw strings will miss the match. Conversely, merging every “4B” across a city would join different buildings. Use a stable property identifier where available, or verify a combination of building and unit identifiers. Review uncertain matches without inspecting test errors to decide which ones to merge.

### Shuffling away the prediction date

A model trained on leases signed over the entire year can benefit from a price change that occurred in October when it is supposedly evaluated in June. Rearranging the row order does not undo that knowledge. Simulate what was available at the fitting cutoff, including the date each external input became available.

### Letting validation become a permanent scoreboard

Trying many candidates can make the best validation score increasingly optimistic. Keep a record of the attempted choices. If the test influenced further development, describe that use and seek fresh evidence. In Chapter 19 we will study **cross-validation**, a procedure that rotates the validation role among several subsets of development data.

### Applying the same split rule to every question

A known apartment’s previous rent may be a legitimate feature for predicting its next renewal if it was recorded in time. For the first listing of a new apartment, that value is unavailable. For either task, write down the target population and the input availability time before deciding which overlaps are allowed.

> **Before reporting a score.** Record the unit being held out, the dates and eligibility rules, the number of rows and independent groups, the fitted transformations, the candidate selection rule and the weighting used in the final calculation.

<!-- page -->

## 9. Ten exercises

Try each question without looking at the [full solutions](#solutions-to-the-ten-exercises) after the mini project. Where a conclusion depends on what will happen in deployment, state that condition explicitly.

### Easy · Check the roles and counts

**1. Name the role.** A team fits the area rate on 500 leases, chooses between four models using 80 different leases and reports the winning model’s error on 100 fresh leases. Identify the three roles. The team then sees the largest errors among those 100 cases, adds a feature to address them and reports the new score on the same cases. What changed? How could the team obtain a fresh final estimate?

**2. Rounding with a remainder.** Use the convention in Section 5.1 to assign 23 distinct apartments to a desired 70/15/15 split. Compute the realized percentages. What happens if all three counts are rounded down independently? If each apartment has exactly two listings, give the corresponding row counts.

**3. Spot the duplicate.** Training contains A1, A2, B1 and C1. Validation contains B2 and D1. Test contains D2 and E1. Letters denote apartment identities. Find every pair of roles sharing apartments. Rearrange all eight rows so the role sizes remain 4, 2 and 2, with no apartment divided between roles. Are you guaranteed the same results if A and E belong to the same building and the task requires new buildings?

### Medium · Compute and interpret

**4. The two dates.** Training is frozen immediately before April 1 and selection immediately before June 1. Validation predictions must fall in April or May. The final evaluation covers June and is scored August 1. Assume all apartments are distinct. Assign each row to a role or explain why it is excluded.

| Row | Listing date | Label available |
|:--|:--|:--|
| A | March 10 | March 31 |
| B | March 10 | April 1 |
| C | April 1 | May 31 |
| D | May 31 | June 1 |
| E | June 1 | July 10 |

**5. A missing area.** Observed training areas are 30, 50 and 70 square meters. A fourth training area is missing. The only validation area is 90 and the only test area is 160. Fill the missing value with the permitted mean. Repeat using every observed area. With a fixed rate of 12 dollars per square meter and the same intercept, by how much would the second procedure alter the prediction for the missing row? Why does the absence of test labels from the calculation fail to make it fair?

<!-- page -->

### Medium continued · Test what the score means

**6. Precision and repeated copies.** Assume losses for independent new apartments have a common standard deviation of 60 dollars. Compute the standard error of their mean for 25 and 100 independent apartments. How many independent apartments give a standard error of 5 dollars? What happens if the 25 losses are each copied four times and the copies are incorrectly treated as 100 independent observations?

**7. Validation chooses a setting.** Three candidates make predictions for three validation apartments with signed rents $[800,1000,1200]$. The predictions are A $[810,1050,1170]$, B $[820,980,1240]$ and C $[860,1000,1190]$. Use MAE. Which one wins? The selected rule then predicts $[910,1140]$ on the final test, with labels $[900,1100]$. Compute the test MAE. Explain why reporting the smaller of the validation and test scores would be misleading.

### Hard · Reason about the experiment

**8. A pair in twelve slots.** Twelve listing rows are assigned uniformly to six training, three validation and three test slots. Two rows describe the same apartment.

1. What is the probability that both rows are placed in the same set?
2. What is the probability that some boundary separates them?
3. Given that the first listing is in test, what is the probability that the other is in training?
4. Suppose all 12 rows actually come from six pairs. Find the expected number of separated pairs. Must the separation events be independent for your calculation?

**9. Three chances to get lucky.** Three equally good models each have true expected loss of 40 dollars. For this exercise each validation score independently equals either 20 or 60 with equal probability. Choose the model with lowest validation error and use a fixed tie rule. Compute the probability that the winning score is 60, the expected winning validation score, and its average understatement of the true error. What do you expect from a fresh test? What would change if all three scores were always identical to each other?

**10. A difficult deployment request.** A city records apartment ID, building ID, listing time, date the lease became available, floor area and signed rent. The aim is to score **only the first listing in each building first observed in July**. Fit before May 1 and choose before July 1. Describe a defensible split, the handling of a building first listed in April but first signed in July, how to deal with two units listed at exactly the same earliest time, and what to report if half the July leases are still unsigned. Include at least three checks that could fail in a faulty implementation.

<!-- page -->

## 10. One-page summary and mini project

### The chapter on one page

**State the intended prediction.** Specify who or what must be new, when the prediction is made and which inputs are available by then. The unit may be a listing, apartment, building or time period. Pick the split to match that decision.

| Role | Use the data to | Keep out of that step |
|:--|:--|:--|
| Training | Learn transformations and parameters | Validation and test answers |
| Validation | Compare choices and select a procedure | Test feedback |
| Test | Estimate performance of the frozen choice | Further selection for that report |

**Count and audit.** With $N$ distinct units, validation fraction $v$ and test fraction $t$, one convention gives validation $\lfloor Nv\rfloor$, test $\lfloor Nt\rfloor$ and training the remainder. Check that all roles are nonempty, each eligible row appears exactly once and every excluded row has a documented reason.

**Protect the right boundary.** Shuffle distinct IDs when whole groups must stay together. Check all three pairwise intersections of the group sets. For a future prediction, use only features visible at that moment and only labels available before the relevant fitting or selection cutoff. If first appearance matters, establish it before dropping delayed labels.

**Score the right population.** For listing $i$, let $y_i$ be the recorded rent and $\hat y_i$ the prediction. A test with $m$ listings gives a listing-weighted estimate. For $G$ apartments, let $L_j$ be the average absolute error within apartment $j$.

$$
L_{\text{listing}}=\frac1m\sum_{i=1}^{m}|y_i-\hat y_i|,
\qquad
L_{\text{apartment}}=\frac1G\sum_{j=1}^{G} L_j.
$$

These averages can favor different models. Choose the weighting before comparing them.

**Understand uncertainty.** A fresh test mean estimates the frozen rule’s expected error when each observation has that target expectation. For $m$ independent losses with common standard deviation $\sigma$, its standard error is $\sigma/\sqrt m$. Four copies of a single listing still give one observation’s worth of information.

**Report the experiment.** Save the row-to-role mapping, the population, dates, exclusions, weights, candidate choices and final error. Report both the listing count and the number of distinct groups. If seeing a score changes the model, explain how you will obtain a new assessment.

> **Explain it in one sentence.** Training determined the numbers in our rules, validation determined which rule we kept, and a separate test measured the error of that choice under stated conditions.

<!-- page -->

### Mini project · Does every apartment get one vote?

**Time budget** · About 30 minutes in the Section 7 notebook. The project uses eleven synthetic leases. No additional libraries or external files are needed.

A city runs a service that sends one rent estimate report per apartment. A high-turnover apartment can generate several listings. The office wants each apartment to count equally when assessing the calculator. A colleague proposes averaging every listing together because that is what the existing program does.

You will compare both calculations on validation data. The office has already specified **equal apartment weighting** as the selection and final reporting rule. Use it even if the other score looks more attractive.

| Role | Apartment | Area | Parking | Monthly rents in listing order |
|:--|:--|--:|--:|:--|
| Training | G | 40 | 0 | 770, 790 |
| Training | H | 60 | 1 | 1,110, 1,130 |
| Validation | U | 50 | 0 | 905, 910, 915 |
| Validation | V | 60 | 1 | 1,070 |
| Test | W | 45 | 0 | 860, 880 |
| Test | Z | 55 | 1 | 1,050 |

Use the shared and parking rules from Example 3 with the same fixed area rate of 12. Fit on G and H only. Keep the fitted offsets unchanged after selection. In a tie select the shared rule.

### Your task

1. Expand the table to one row per listing. Check the row count, apartment count and all apartment intersections. State why U should stay together.
2. Compute each rule’s training offsets. Predict U and V without using their rents in the fit. Make a table of absolute errors.
3. Compute each validation score twice. First give every listing equal weight. Then average within each apartment and weight those averages equally. Explain any change of winner.
4. Freeze the rule chosen under the office’s instruction. Predict W and Z. Use their labels to report the declared test score and the two individual apartment averages.
5. As a software check, replace each U validation row with four identical copies. With the fitted rules fixed, verify that apartment-weighted scores stay unchanged. Which weights changed in the listing average?
6. Recompute the chosen rule’s test score in PyTorch. Write a three-sentence note to the office covering the winner, the test result and one limitation.

**Deliverable.** Submit your audit, validation table and note. Keep the copy experiment on the validation side. W and Z should never decide how the office counts its users.

<!-- page -->

### Mini project · NumPy reference implementation

Run after Section 7. The function `by_apartment` receives an error array with one number per listing. It selects the errors of each apartment, averages them, then returns one value for each distinct ID in sorted order. The final average gives each apartment one vote.

```python
unit = np.array(list("GGHHUUUVWWZ"))
x = np.array([40, 40, 60, 60, 50, 50, 50, 60, 45, 45, 55], float)
p = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1])
y = np.array([770, 790, 1110, 1130, 905, 910, 915, 1070,
              860, 880, 1050], float)

study = rows_for(unit, (["G", "H"], ["U", "V"], ["W", "Z"]))
audit(unit, study)
a, b, c = study
assert len(unit) == 11 and np.unique(unit).size == 6
models = fit_np(x[a], p[a], y[a])
np.testing.assert_allclose(models, [[350, 350], [300, 400]])

def by_apartment(ids, errors):
    assert ids.shape == errors.shape and len(ids) > 0
    return np.array([errors[ids == g].mean() for g in np.unique(ids)])

def compare_on_validation(indices):
    per_row, per_unit = [], []
    for model in models:
        guesses = predict_np(model, x[indices], p[indices])
        error = np.abs(y[indices] - guesses)
        per_row.append(error.mean())
        per_unit.append(by_apartment(unit[indices], error).mean())
    return np.array(per_row), np.array(per_unit)

row_mae, unit_mae = compare_on_validation(b)
np.testing.assert_allclose(row_mae, [30, 20])
np.testing.assert_allclose(unit_mae, [20, 30])
chosen = models[unit_mae.argmin()].copy()

repeated = np.repeat(b, np.where(unit[b] == "U", 4, 1))
new_row, new_unit = compare_on_validation(repeated)
np.testing.assert_allclose(new_unit, unit_mae)
np.testing.assert_allclose(new_row, [480/13, 170/13])
print(row_mae.tolist(), unit_mae.tolist())
```

Expected output is `[30.0, 20.0] [20.0, 30.0]`. With three arguments, `np.where` chooses the second value where the condition is true and the third otherwise. The call to `repeat` uses four instances of each U row in total and one of V. The extra indices are for this diagnostic only. The original split remains unchanged.

<!-- page -->

### Mini project · Verify the final score

The two validation apartments exert different influences depending on the scoring rule. Verify the reversal by hand before proceeding.

| Apartment | Rule | Prediction | Absolute errors | Apartment mean |
|:--|:--|--:|:--|--:|
| U | Shared | $600+350=950$ | 45, 40, 35 | 40 |
| U | Parking | $600+300=900$ | 5, 10, 15 | 10 |
| V | Shared | $720+350=1070$ | 0 | 0 |
| V | Parking | $720+400=1120$ | 50 | 50 |

With equal listing weights, shared gives $(45+40+35+0)/4=30$ and parking gives $(5+10+15+50)/4=20$. With equal apartment weights, shared gives $(40+0)/2=20$ and parking gives $(10+50)/2=30$. U’s share of the listing score rises from $3/4$ to $12/13$ in the copy experiment. Its share of the apartment score stays at $1/2$.

The office’s choice is the shared rule. Use the frozen pair of offsets on test. In PyTorch, use the original 11-row positions in `c` to index the tensors. Only the test predictions enter the check.

```python
guesses = predict_np(chosen, x[c], p[c])
errors = np.abs(y[c] - guesses)
means = by_apartment(unit[c], errors)
np.testing.assert_allclose(means, [20, 40])

idx = torch.from_numpy(c)
test_x = torch.from_numpy(x)[idx]
test_p = torch.from_numpy(p)[idx]
test_y = torch.from_numpy(y)[idx]
estimate = 12.0 * test_x + torch.from_numpy(chosen)[test_p]
miss = (test_y - estimate).abs()
group_means = torch.stack([
    miss[torch.from_numpy(unit[c] == name)].mean()
    for name in np.unique(unit[c])
])
torch.testing.assert_close(group_means, torch.from_numpy(means))
assert group_means.mean().item() == means.mean() == 30
print(guesses.tolist(), means.tolist(), means.mean())
```

For W, $12(45)+350=890$ gives errors 30 and 10, averaging 20. For Z, $12(55)+350=1010$ gives error 40. The final score is $(20+40)/2=30$.

> **Sample note.** The shared rule won with 20 dollars of average validation error per apartment, compared with 30 for the parking rule. The frozen shared rule averaged 30 dollars of monthly error across W and Z. Two apartments cannot establish how well this result will carry across the city.

The rate of 12 has been fixed throughout this experiment. Chapter 4 asks how to estimate that rate and the intercept together from the training records.

<!-- page -->

## Solutions to the ten exercises

### 1. Name the role

The 500 leases determine the area rate, a fitted parameter. They are the training set. The 80 leases determine which of four fitted models is kept. They form the validation set. The 100 fresh leases measure the performance of the chosen model and initially serve as test.

Once the team studies the largest errors and adds a feature in response, those 100 labels influence a design choice. The decision can be influenced by a human reading a report just as easily as by a line of Python. The revised model has been developed using evidence from all three original sets.

Keep the original score as an assessment of the original procedure. Describe the later result as exploratory. Fix the new feature, the complete fitting procedure and the scoring rule. Evaluate the revised model on additional cases that were unavailable during the revision and match the same intended population. If no new cases are available, state that an independent evaluation of the revised model is pending.

### 2. Rounding with a remainder

The validation and test fractions are each $15/100=0.15$. There are $N=23$ distinct units.

$$
\begin{aligned}
N_{\rm va}&=\lfloor23(0.15)\rfloor=\lfloor3.45\rfloor=3,\\
N_{\rm te}&=\lfloor23(0.15)\rfloor=3,\\
N_{\rm tr}&=23-3-3=17.
\end{aligned}
$$

To convert each count to a percentage, divide by 23 and multiply by 100. The symbol $\approx$ means “approximately equal,” here because we display two decimal places.

$$
\begin{aligned}
100(17/23)&=1700/23\approx73.91,\\
100(3/23)&=300/23\approx13.04.
\end{aligned}
$$

The realized percentages are approximately 73.91, 13.04 and 13.04. The displayed values sum to 99.99 because we rounded the percentages. The exact counts sum to $17+3+3=23$.

If we also rounded the training fraction down independently, we would allocate $\lfloor23(0.70)\rfloor=\lfloor16.1\rfloor=16$ training apartments. The total would be $16+3+3=22$. One apartment would have no role.

With two listings per apartment the correct row counts are $2(17)=34$, $2(3)=6$ and $2(3)=6$. The sum is $34+6+6=46=2(23)$, as required.

<!-- page -->

### 3. Spot the duplicate

Discard the digits only for the purpose of identifying groups. The original training apartment set is $\{\mathrm A,\mathrm B,\mathrm C\}$. Validation has $\{\mathrm B,\mathrm D\}$ and test has $\{\mathrm D,\mathrm E\}$.

- Training and validation share B.
- Validation and test share D.
- Training and test share no apartment.

Checking only training against test would miss both problems. One repair is

| Set | Listings | Apartments |
|:--|:--|:--|
| Training | A1, A2, B1, B2 | A, B |
| Validation | D1, D2 | D |
| Test | C1, E1 | C, E |

All eight listing IDs occur once. The role sizes are 4, 2 and 2. Each letter appears in only one role.

If A and E belong to the same building, the proposed training and test sets now overlap by building. We need to group by building ID instead. For instance, if A and E share one building and B, C and D occupy three other buildings, assign A, E and C to training, B to validation and D to test. The counts are $2+1+1=4$, $2$ and $2$. Different building memberships may make those exact row counts impossible.

### 4. The two dates

A record must first be eligible for a prediction window. Its answer must then be available before the decision for which the label will be used.

| Row | Result | Reason |
|:--|:--|:--|
| A | Training | Both dates precede April 1. |
| B | Excluded | April 1 is too late for training. The listing was in March. |
| C | Validation | April 1 starts validation. May 31 precedes selection. |
| D | Excluded | June 1 is too late for selection. The listing was in May. |
| E | Test | June 1 starts test. July 10 precedes the August 1 report. |

The eligible rows are A, C and E. The excluded rows are B and D. They account for $3+2=5$ records. B and D could be useful in a later training run with a different cutoff. For the stated experiment they cannot be moved to later prediction windows just because their answers arrived there.

<!-- page -->

### 5. A missing area

The fourth training row has no observed area. Average the three known training values.

$$
\bar x_{\rm tr}=\frac{30+50+70}{3}=\frac{150}{3}=50.
$$

The combined average incorrectly includes one validation area and one test area. It has five observed entries.

$$
\bar x_{\rm combined}=\frac{30+50+70+90+160}{5}
=\frac{150+90+160}{5}=\frac{400}{5}=80.
$$

Let $b$ denote the same intercept in both predictions. Subtract the permitted prediction from the contaminated one.

$$
\begin{aligned}
(12\times80+b)-(12\times50+b)
&=960+b-600-b\\
&=960-600=360.
\end{aligned}
$$

The second procedure raises the estimate by 360 dollars per month. It made a training input depend on the particular validation and test cases. In the stated task the fitting process must work before those cases arrive. The missing-value rule has learned from future features even though it saw no future rents.

### 6. Precision and repeated copies

With a common standard deviation of 60 dollars and independent losses, the standard error for $m$ observations is $60/\sqrt m$ dollars.

$$
\begin{aligned}
m=25:\quad &60/\sqrt{25}=60/5=12,\\
m=100:\quad &60/\sqrt{100}=60/10=6.
\end{aligned}
$$

For a target standard error of 5 dollars, multiply both sides by $\sqrt m$, divide by 5, and square both positive sides.

$$
\begin{aligned}
60/\sqrt m&=5\\
60&=5\sqrt m\\
60/5&=\sqrt m\\
12^2&=m\\
144&=m.
\end{aligned}
$$

With four instances of each of the original 25 losses, the new average is

$$
\frac{4Z_1+\cdots+4Z_{25}}{100}
=\frac{4(Z_1+\cdots+Z_{25})}{4\times25}
=\frac{Z_1+\cdots+Z_{25}}{25}.
$$

It is exactly the same random quantity. Its actual standard error remains 12 dollars. Treating the copies as independent would suggest 6 dollars, understating the uncertainty by a factor of two.

<!-- page -->

### 7. Validation chooses a setting

The absolute errors are calculated one row at a time. A negative residual contributes its positive magnitude.

| Signed rent | A error | B error | C error |
|--:|--:|--:|--:|
| 800 | 10 | 20 | 60 |
| 1,000 | 50 | 20 | 0 |
| 1,200 | 30 | 40 | 10 |

For example, the third prediction of C is 1,190, so the absolute error is $|1{,}200-1{,}190|=10$. Divide each column sum by three.

$$
\begin{aligned}
\operatorname{MAE}_{\rm va}(A)&=(10+50+30)/3=90/3=30,\\
\operatorname{MAE}_{\rm va}(B)&=(20+20+40)/3=80/3\approx26.67,\\
\operatorname{MAE}_{\rm va}(C)&=(60+0+10)/3=70/3\approx23.33.
\end{aligned}
$$

C wins. Its test errors are $|900-910|=10$ and $|1{,}100-1{,}140|=40$. The final test MAE is $(10+40)/2=25$ dollars.

Reporting only 23.33 would substitute the number we optimized during selection for the fresh assessment. A rule that always publishes the smaller of the two scores also gives chance fluctuations another opportunity to lower the reported loss. Report the validation result as the reason for selection and 25 dollars as the test result, together with the two-case sample size.

### 8. A pair in twelve slots

There are 12 possible positions for the first listing and 11 for the second once the first has been placed. This gives $12\times11=132$ equally likely ordered placements. Together in training they have $6\times5=30$ placements. Together in validation there are $3\times2=6$. Test likewise has six.

$$
\begin{aligned}
P(\text{together})&=\frac{30+6+6}{132}
=\frac{42}{132}=\frac7{22},\\
P(\text{separated})&=1-\frac7{22}
=\frac{22-7}{22}=\frac{15}{22}.
\end{aligned}
$$

Given that the first row is already in test, all six training slots remain available among eleven open positions. The chance that the second row goes to training is $6/11$.

<!-- page -->

### 8 continued · Count separated apartments

An **indicator** is a number equal to 1 when a condition holds and 0 otherwise. Let $B_j$ indicate separation of the two listings for apartment $j$. Its expectation is

$$
\mathbb E[B_j]=1\times\frac{15}{22}+0\times\frac7{22}
=\frac{15}{22}.
$$

Let $B$ be the number of separated apartments. Each apartment contributes its indicator once, so $B=B_1+\cdots+B_6$. By linearity of expectation,

$$
\begin{aligned}
\mathbb E[B]&=\mathbb E[B_1]+\cdots+\mathbb E[B_6]\\
&=6\times\frac{15}{22}=\frac{90}{22}=\frac{45}{11}\approx4.09.
\end{aligned}
$$

In any single assignment the count is an integer. Over many assignments its average can be fractional. The events can affect one another because the number of open slots changes. Linearity of expectation did not require them to be independent.

### 9. Three chances to get lucky

The winner has a loss of 60 only when **all three** scores equal 60. If even one score is 20, the minimum is 20. Let $W$ be the winning score. Independence in this exercise allows multiplication.

$$
\begin{aligned}
P(W=60)&=(1/2)(1/2)(1/2)=1/8,\\
P(W=20)&=1-1/8=7/8,\\
\mathbb E[W]&=60(1/8)+20(7/8)\\
&=(60+140)/8=200/8=25.
\end{aligned}
$$

The average understatement is $40-25=15$ dollars. All three models have true expected loss 40. Whichever wins, an independent test from the target population still has expected score 40. It may of course differ from 40 on an individual run.

If the three scores are always identical to each other, their minimum is exactly that common score. It equals 20 half the time and 60 half the time. Its expectation is $(20+60)/2=40$. The average understatement is now zero. The number of candidates alone does not tell us how strongly selection affects the score.

<!-- page -->

### 10. A difficult deployment request

**Specify the unit.** The office wants one prediction per newly observed building. Use a stable building ID across brokers and apartments. Decide how far back the listing history goes. A “new” building means new to that history. This is different from a newly constructed building.

**Establish eligibility before looking at outcomes.** Sort each building’s records by listing time. If the earliest timestamp occurs more than once, use a fixed tie rule, for instance the smallest stable apartment ID followed by a unique listing ID. If no unique listing ID exists, assign a persistent row ID when records first enter the system. Choose this ordering without using signed rent or signing date. Keep one earliest record per building.

**Build three sets.** Use the same first-listing rule for each. A label is available for a freeze only if it arrived strictly before that freeze.

| Role | Building’s earliest recorded listing | Label condition |
|:--|:--|:--|
| Training | Before May 1 | Available before May 1 |
| Validation | May 1 through June 30 | Available before July 1 |
| Test | July 1 through July 31 | Score only after the label arrives |

Fit input transformations and model parameters on training buildings. Use the eligible validation labels to choose a procedure, then lock it before July 1. Produce and store July predictions at listing time using only features known then.

The April building whose first lease was signed in July misses the training cutoff. Its first listing was in April, so it cannot qualify as new in May, June or July. Keep it on the exclusion list with its original first date.

**Audit the experiment.**

1. Check that each selected record is the earliest eligible record under the stated tie rule and that each building supplies at most one prediction.
2. Check all three intersections of building IDs. Each must be empty.
3. Check that each training label predates May 1 and each validation label predates July 1. Check each prediction’s input timestamps against its own listing time.
4. Reconcile the July first listings against the stored predictions. Count completed, pending and missing outcomes separately.

**Report incomplete follow-up.** If half the July leases remain unsigned, give the number of eligible buildings, the number scored, the date of the report and the MAE among completed leases only. Call that score provisional. Delayed signings may have systematically different rents. Report again after the planned follow-up. If some listings never result in a signed lease, define how the target population handles them and report their count. No signed lease means no observed signed rent to insert as a zero.
