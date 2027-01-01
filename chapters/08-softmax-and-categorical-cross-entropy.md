# Chapter 8 · Softmax and Categorical Cross-Entropy

*The Bridges to AI: From First Model to Modern Transformers*

**Stage 2 · Losses**

## 1. Why it matters in AI

“I paid twice for the same parcel. Can you fix this?”

A store has three teams answering email. Billing handles payments, Access handles account sign-in and Delivery handles shipping. Every message goes to one team first. A reviewer later records the team that should have received it. That record is the **label**, the answer we use to teach a model or judge its work.

The parcel is a clue for Delivery. The duplicate charge makes Billing the right first stop. Suppose the computer gives Billing one chance in three, Access one in six and Delivery one in two. It sends the message to Delivery.

After the reviewer corrects it, which numbers should change? In particular, should the score for Access change at all? Access never led the race.

**Multiclass classification** means predicting one of several possible categories, called classes. Here a class is the first team responsible. A **score** is a number expressing the model’s preference for a class. **Softmax** converts a list of scores into probabilities that share a total of one. **Categorical cross-entropy** is a loss, a numerical penalty for a prediction, that uses the probability given to the recorded class. Smaller losses are better.

### A real example with 1,000 choices

In [PyTorch’s AlexNet example](https://github.com/pytorch/hub/blob/master/pytorch_vision_alexnet.md), a trained image classifier processes a photograph of a dog. The model returns 1,000 scores, one for each category in the ImageNet task. The example applies softmax to those scores, then displays the five categories with the largest probabilities. Showing five possibilities helps a reader inspect the answer. All 1,000 scores still contribute to each probability.

We will work with invented messages so we can see every contribution. The same calculation works with three teams or a thousand image categories.

> **Two questions to carry through the chapter.** How can a loss that reads just one probability teach all three scores? And can we improve that loss on new mail without changing a single routing decision?

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 What exactly is one outcome?

A **probability distribution** over a finite list of outcomes assigns each a nonnegative number and gives them a total of one. The outcomes must be **mutually exclusive**, so only one occurs, and **exhaustive**, so one must occur. A variable that takes one value from such a list is called **categorical**. In our example the variable is the first responsible team. The teams can cooperate later.

A **conditional probability** describes chances given some information. Write $C$ for the unknown team, $x$ for the observed message features and $\Pr(C=k\mid x)$ for the probability that team $k$ is responsible given $x$. A feature is a measured fact available before routing. The vertical bar reads “given.”

Use the following check before choosing a loss.

| Question | Possible answer | How the numbers relate |
|:--|:--|:--|
| Is this spam? | Yes or no | The two chances add to one. |
| Who goes first? | One team | All three chances add to one. |
| What topics occur? | Several tags | Each tag has its own yes or no answer. |

The last task is **multilabel classification**. The same message can mention both a payment and a shipment. The two probabilities could each be 0.9. Forcing their sum below or equal to one would rule out such a forecast. One sigmoid and one binary loss per tag can estimate their individual probabilities. Those estimates alone do not tell us the chance of both tags together.

### 2.2 From two to three outcomes

For the next formula, $e$ is the natural exponential base and $\ln$ means natural logarithm. We review both functions below. Chapter 7 used the **sigmoid**, $\sigma(t)=1/(1+e^{-t})$, to convert a score $t$ into a probability $p$. The other class then had probability $1-p$. If the observed binary value was $y$, the binary cross-entropy was $-y\ln p-(1-y)\ln(1-p)$.

For three teams, knowing that Billing has probability $1/3$ leaves $2/3$ to distribute. Access and Delivery could split that equally, or Delivery could receive three times as much as Access. A second number is needed to identify the split. We will see why a model can conveniently produce three scores even though only two differences matter.

<!-- page -->

### 2.3 Exponents, logarithms and ratios

The **exponential** $\exp(t)=e^t$ uses the number $e\approx2.71828$ as its base. It is positive and strictly increasing for all finite real $t$. Its inverse, the **natural logarithm** $\ln a$, is the power of $e$ giving $a>0$. In particular $e^0=1$, $\ln 1=0$, $e^{\ln a}=a$ and $\ln(e^t)=t$. Negative scores are allowed.

For real $u,v$ and positive $a,b$ we will use

$$
e^{u+v}=e^u e^v,\qquad
e^{u-v}=\frac{e^u}{e^v},\qquad
\ln(ab)=\ln a+\ln b,\qquad
\ln(a/b)=\ln a-\ln b.
$$

For example, write $a=e^u$ and $b=e^v$. Then $a/b=e^{u-v}$. Taking the logarithm gives $u-v=\ln a-\ln b$. This explains why a ratio of two positive numbers can be represented by the difference of two scores.

| Score $t$ | $e^t$ | After adding $\ln 2$ to $t$ |
|--:|--:|--:|
| $-\ln 2$ | $1/2$ | $e^{0}=1$ |
| $0$ | $1$ | $e^{\ln 2}=2$ |
| $\ln 3$ | $3$ | $e^{\ln 6}=6$ |

Every row doubles because $e^{t+\ln 2}=e^t e^{\ln 2}=2e^t$. A logarithm does **not** split over a sum. With $a=b=1$, $\ln(a+b)=\ln 2$ but $\ln a+\ln b=0$.

### 2.4 Sums and weighted averages

The symbol $\sum$ means add the listed terms. For three numbers $a_0,a_1,a_2$, the expression $\sum_{k=0}^{2}a_k$ means $a_0+a_1+a_2$. The index $k$ starts at zero here to match the column numbers in Python.

An **expectation** is an average weighted by probabilities. Suppose waiting times for three outcomes are 6, 12 and 18 minutes with probabilities $1/2,1/3,1/6$. The expected wait is $(1/2)6+(1/3)12+(1/6)18=3+4+3=10$ minutes. Later the quantities we average will be losses for different possible labels.

<!-- page -->

### 2.5 Rows, columns and a matrix product

A **vector** is an ordered list of numbers. A **matrix** arranges numbers in rows and columns. A matrix of shape $n\times d$ has $n$ rows and $d$ columns. The **transpose** $X^\top$ interchanges the two, so entry $(r,i)$ of $X^\top$ is entry $(i,r)$ of $X$.

The **dot product** multiplies matching entries of equal-length vectors and sums the results. In a matrix product the entry at a row and column is the dot product of that row in the first matrix and that column in the second. Consider one row of two features and three columns of weights.

$$
\begin{aligned}
\begin{bmatrix}1&2\end{bmatrix}
\begin{bmatrix}3&0&1\\-1&2&0\end{bmatrix}
&=\begin{bmatrix}1(3)+2(-1)&1(0)+2(2)&1(1)+2(0)\end{bmatrix}\\
&=\begin{bmatrix}1&4&1\end{bmatrix}.
\end{aligned}
$$

The two inner sizes must agree. The outer sizes give the result, here one row of three scores.

### 2.6 Which changes matter?

A **derivative** $df/dt$ gives the local rate of change of a function $f$ as $t$ varies. A **partial derivative** $\partial f/\partial z_k$ varies just entry $k$ while holding the other inputs fixed. The **gradient** collects the partial derivatives in input order. The rules we need from calculus are

$$
\frac{d}{dt}e^t=e^t,\qquad
\frac{d}{dt}\ln t=\frac1t\quad(t>0),\qquad
\frac{d}{dt}t^{-1}=-t^{-2}\quad(t\ne0).
$$

Differentiate a sum term by term. For a product $uv$, where $u,v$ depend on $t$, the derivative is $u'v+uv'$. The prime means a derivative with respect to $t$. The **chain rule** multiplies rates along a path. If $t$ changes $u$ and $u$ changes $f$, then $df/dt=(df/du)(du/dt)$. For example $d\ln(1+e^t)/dt=e^t/(1+e^t)$.

When several inputs to $f$ change together, add the path contributions. For $f(u,v)=uv$ this gives $v(du/dt)+u(dv/dt)$, exactly the product rule. This addition is why a weight shared by many messages can receive a contribution from each message.

<!-- page -->

## 3. Intuition · Six tickets in a bowl

Imagine writing team names on raffle tickets. Put two Billing tickets, one Access ticket and three Delivery tickets into one bowl. Mix well and draw one without looking. Six tickets are equally likely, so the chance of drawing Access is one in six. The chance of drawing Delivery is three in six.

![Three scores become two Billing tickets, one Access ticket and three Delivery tickets. Each team’s share is its count divided by six.](figures/ch08-tickets.svg)

The scores are the instructions for making tickets. Exponentiating turns each score into a positive weight. Dividing by the total turns each weight into its share. This last operation is called **normalization**. Real weights can be fractions. You can imagine weighing colored sand instead of counting tickets.

A model can report the chances of drawing each team without actually drawing a ticket. Our router always chooses the largest share. It picks Delivery even though the other two teams together are just as likely.

> **Try this before turning the page.** Add two more Billing tickets and leave the other tickets alone. What happens to Access? What stays the same about Access compared with Delivery?

<!-- page -->

### Why the other shares shrink

There are now eight tickets. Billing has four, Access one and Delivery three. Access still has the same ticket it started with, yet its share falls from $1/6$ to $1/8$. The denominator belongs to the whole bowl.

![Billing grows from two tickets to four. Access and Delivery shrink as shares of the total but remain in a one-to-three ratio.](figures/ch08-competition.svg)

Delivery continues to be three times as likely as Access. We changed only Billing’s score, so we changed both rivals’ shares by the same factor, $6/8$. The ratio between the rivals survived.

If we had doubled **every** ticket count, the shares would have stayed fixed. In score language that doubling would add $\ln 2$ to every entry. A shift common to all scores costs us nothing. We will use that freedom to keep calculations within a computer’s number range.

### What the reviewer sees

The reviewer says Billing. Its old share was $1/3$. Its new share is $1/2$. The loss will drop from $-\ln(1/3)=\ln 3$ to $-\ln(1/2)=\ln 2$. Both numbers use only the Billing share. Yet adding any rival’s tickets could lower that share and raise the loss. This is how a single recorded label can teach every score.

<!-- page -->

## 4. Formal definitions

### 4.1 One label and one probability vector

Let $K\ge 2$ be the number of classes. For any one message the class indices $j$ and $k$ range from $0$ to $K-1$. We will write $\sum_j$ or $\sum_k$ for a sum over all these indices. Use the order Billing, Access, Delivery throughout, so $K=3$ in the inbox.

The observed class index $c$ is an integer. A **one-hot target** is the vector $y$ that puts a one at the correct position and a zero everywhere else. A **hard target** specifies a single class, either by its index or by its one-hot vector.

| Team | Index $c$ | One-hot vector $y$ |
|:--|--:|:--|
| Billing | 0 | $[1,0,0]$ |
| Access | 1 | $[0,1,0]$ |
| Delivery | 2 | $[0,0,1]$ |

Write $z=[z_0,\ldots,z_{K-1}]$ for the real scores produced from this message. These scores are called **logits**. In this chapter each represents a class’s preference on a common scale. The difference between two logits will equal the logarithm of the ratio of their probabilities. The **log-odds** for class $k$ against all other classes are $\ln[p_k/(1-p_k)]$. In general these differ from $z_k$.

Define the shared sum $S$ and the **softmax** probability vector $p$ by

$$
S=\sum_{j=0}^{K-1} e^{z_j},\qquad
p_k=\operatorname{softmax}(z)_k=\frac{e^{z_k}}{S}.
$$

Here $p_k$ is the model’s estimate of $\Pr(C=k\mid x)$. For finite scores $S>e^{z_k}>0$ because at least one other class contributes a positive weight. Thus $0<p_k<1$. Also

$$
\sum_k p_k=\sum_k\frac{e^{z_k}}S
=\frac1S\sum_k e^{z_k}=\frac{S}{S}=1.
$$

These properties hold in exact arithmetic. They make the vector a valid distribution. Whether its estimates describe future messages well is an empirical question.

<!-- page -->

### 4.2 Score a distribution or choose a team

A **soft target** $q$ can divide support among classes. Each $q_k\ge0$ and $\sum_k q_k=1$. For example, equal votes from four reviewers who choose Billing twice, Access once and Delivery once give $q=[1/2,1/4,1/4]$. A one-hot target is a special case of a target distribution.

Define the **categorical cross-entropy** of target $q$ and prediction $p$ as

$$
H(q,p)=-\sum_{k=0}^{K-1}q_k\ln p_k.
$$

We use natural logarithms. One **nat** is the unit of loss on this scale. An observed event with probability $1/e$ costs $-\ln(1/e)=1$ nat. We use positive predicted probabilities in the formula. A target of zero contributes zero there.

For a hard target let $\ell(z,c)$ denote the loss of one example. With $p$ obtained from $z$,

$$
\ell(z,c)=H(y,p)=-\sum_k y_k\ln p_k=-\ln p_c.
$$

For a **batch**, a collection of $n\ge1$ examples processed together, let $i$ run from 1 to $n$. Write $z^{(i)}$ for the entire score row of example $i$, $c_i$ for its class index and $\ell_i=\ell(z^{(i)},c_i)$ for its loss. The **mean loss** is $L=(1/n)\sum_{i=1}^n\ell_i$. For example, two losses of 1 and 3 give a mean of $(1+3)/2=2$ nats per message.

We also need a decision. Write $\hat c$ for the predicted index, with the hat indicating an estimate. Our decision rule uses **argmax**, the position where a list takes its largest value. In a tie we take the smallest index.

$$
\hat c=\operatorname*{arg\,max}_k p_k,\qquad
\text{accuracy}=\frac{\text{number of correct decisions}}{n}.
$$

A **maximum** returns a value. An **argmax** returns a location. For $p=[0.3,0.5,0.2]$ they give $0.5$ and $1$ respectively. The decision is Access. Accuracy counts a correct decision the same way whether its winning probability is 0.5 or 0.99. The loss can tell those forecasts apart.

<!-- page -->

### 4.3 A model that produces the scores

A **linear classifier** assigns a weighted sum of input features to each class and chooses the largest score. In **softmax regression**, also called **multinomial logistic regression**, we turn those linear scores into probabilities using softmax. The adjustable numbers are the **parameters** of the model.

Suppose there are $d$ input features per message. Use $r=1,\ldots,d$ for feature positions. Collect the data in a matrix $X$ and the class weights in a matrix $W$. The score matrix $Z$ is their product.

$$
Z=XW,\qquad Z_{ik}=\sum_{r=1}^d X_{ir}W_{rk}.
$$

Here $X_{ir}$ is the value of feature $r$ on message $i$. Weight $W_{rk}$ connects that feature to class $k$. Score $Z_{ik}$ is the logit for that message and class. We use one-based indices for messages and features on paper, and zero-based indices for both in Python. Classes start at zero in both places.

| Matrix | Shape | Contents of one row |
|:--|:--|:--|
| $X$ | $n\times d$ | Features of one message |
| $W$ | $d\times K$ | Weights from one feature to all teams |
| $Z$ | $n\times K$ | Scores for one message |
| $P$ | $n\times K$ | Softmax probabilities for that message |
| $Y$ | $n\times K$ | One-hot target for that message |

We apply softmax separately to each row of $Z$. Write $P_{ik}$ and $Y_{ik}$ for the corresponding probability and target entries. If desired, one column of $X$ can always equal 1. Its weights supply the **biases** or **intercepts**, the starting scores even when all other features are zero.

### 4.4 Learning from a batch

**Gradient descent** adjusts each parameter by subtracting a positive multiple of its partial derivative. Let $\eta$ (eta) be the positive multiplier, called the learning rate. Let $G$ be the gradient matrix with entries $G_{rk}=\partial L/\partial W_{rk}$. One step sets $W_{\text{new}}=W-\eta G$. All entries of $G$ are evaluated at the same old $W$.

The next section will derive $G$. We will also look at changes to just one score vector, as if we could directly tune that message’s scores. Changing shared weights can affect other messages as well.

<!-- page -->

## 5. Derive the probabilities, loss and learning rule

### 5.1 Start with a statement about pairs

Why exponentiate? Many rules can turn scores into shares. Softmax follows from a particular modeling choice. Ask that the gap between any two scores measure the natural log of their probability ratio. For any $k$ and a reference class $j$, require

$$
z_k-z_j=\ln\frac{p_k}{p_j}.
$$

A gap of zero means equal shares. A gap of $\ln 2$ means the first class is twice as probable as the second, whatever the other classes are doing. This choice is consistent across pairs. For any third index $a$,

$$
\ln\frac{p_k}{p_j}+\ln\frac{p_j}{p_a}
=\ln\left(\frac{p_k}{p_j}\frac{p_j}{p_a}\right)
=\ln\frac{p_k}{p_a},
$$

just as $(z_k-z_j)+(z_j-z_a)=z_k-z_a$.

Fix class 0 as reference. Exponentiate both sides and solve for each probability.

$$
e^{z_k-z_0}=\frac{p_k}{p_0},\qquad
p_k=p_0 e^{z_k-z_0}
=\frac{p_0}{e^{z_0}}e^{z_k}.
$$

Every class has the same multiplier, $b=p_0/e^{z_0}$. The total probability determines it.

$$
\begin{aligned}
1&=\sum_k p_k=\sum_k b e^{z_k}=b\sum_k e^{z_k}=bS,\\
b&=\frac1S,\qquad p_k=\frac{e^{z_k}}S.
\end{aligned}
$$

Conversely the softmax formula gives $p_k/p_j=(e^{z_k}/S)/(e^{z_j}/S)=e^{z_k-z_j}$. Taking the logarithm recovers the required gap. We have found the unique probability vector that satisfies our pairwise conditions at these scores.

For the linear classifier, subtract $Z_{ij}=\sum_r X_{ir}W_{rj}$ from $Z_{ik}=\sum_r X_{ir}W_{rk}$ and factor out each $X_{ir}$. The gap is $\sum_r X_{ir}(W_{rk}-W_{rj})$ on message $i$. Increasing feature $r$ by one with the others fixed adds $W_{rk}-W_{rj}$ to the gap. The probability ratio is therefore multiplied by $e^{W_{rk}-W_{rj}}$. Comparing two columns tells us how a feature favors one team over another.

<!-- page -->

### 5.2 What shifts and rankings preserve

Add any finite constant $a$ to every score in one row. Call the shifted probabilities $p'_k$. Factor the same number out of every term in the sum.

$$
p'_k
=\frac{e^{z_k+a}}{\sum_j e^{z_j+a}}
=\frac{e^a e^{z_k}}{e^a\sum_j e^{z_j}}
=\frac{e^{z_k}}{\sum_j e^{z_j}}=p_k.
$$

This property is called **shift invariance**. Each row may use a different constant. Subtracting $z_0$ gives scores $[0,z_1-z_0,\ldots,z_{K-1}-z_0]$, so only $K-1$ numbers are needed. To get scores with mean zero instead, subtract the row mean $\bar z=(1/K)\sum_k z_k$. Their sum is $\sum_k z_k-K\bar z=0$.

If $z_k>z_j$ then $e^{z_k}>e^{z_j}$ because the exponential increases. Dividing both sides by the same positive $S$ gives $p_k>p_j$. The same reasoning preserves equalities. You can choose the largest score directly when only the winning class matters.

### When should we choose that winner?

Consider a correct route to cost 0 and a wrong route to cost 1. Suppose the probabilities describe the actual chances. Sending to team $j$ is correct with probability $p_j$ and wrong with probability $1-p_j$. Its expected cost is

$$
0\cdot p_j+1\cdot(1-p_j)=1-p_j.
$$

The largest $p_j$ minimizes that expression. If different mistakes cost different amounts, define $C_{jk}$ as the cost of sending to $j$ when $k$ was correct. The expected cost is then $\sum_k p_k C_{jk}$. Computing this for each possible destination may produce a different choice.

> **A useful separation.** The probabilities estimate where the message belongs. A routing policy uses those estimates and a description of consequences. Here we keep the equal-cost policy fixed so we can study how the probabilities themselves change.

<!-- page -->

### 5.3 Recover the binary case

Let $K=2$ and write the two scores as $z_0,z_1$. Define their difference $d_*=z_1-z_0$. Divide top and bottom of $p_1$ by $e^{z_1}$.

$$
\begin{aligned}
p_1&=\frac{e^{z_1}}{e^{z_0}+e^{z_1}}
=\frac1{e^{z_0}/e^{z_1}+1}\\
&=\frac1{1+e^{z_0-z_1}}
=\frac1{1+e^{-d_*}}=\sigma(d_*),\\
p_0&=\frac{e^{z_0}+e^{z_1}-e^{z_1}}{e^{z_0}+e^{z_1}}
=1-p_1.
\end{aligned}
$$

The probability of class 1 is the sigmoid of a **difference**. Setting $z_0=0$ recovers a single adjustable score exactly. Write $y_1$ for the entry of the one-hot vector indicating class 1. Since $y_0=1-y_1$,

$$
\begin{aligned}
H(y,p)&=-y_0\ln p_0-y_1\ln p_1\\
&=-(1-y_1)\ln(1-p_1)-y_1\ln p_1.
\end{aligned}
$$

This is the binary loss from Chapter 7. The same probabilities and loss can have different training dynamics when both scores are free to move. Exercise 6 explores that distinction.

### One team against the others

For any number of classes, subtract $p_k$ from one by putting both terms over the common denominator. This time $j\ne k$ under a sum means include every class except $k$.

$$
1-p_k=\frac{S-e^{z_k}}{S}
=\frac{\sum_{j\ne k}e^{z_j}}S,\qquad
\frac{p_k}{1-p_k}=\frac{e^{z_k}}{\sum_{j\ne k}e^{z_j}}.
$$

Taking the log gives

$$
\ln\frac{p_k}{1-p_k}=z_k-\ln\left(\sum_{j\ne k}e^{z_j}\right).
$$

For the ticket bowl, Billing’s raw score is $\ln 2$. Its log-odds against the rest are $\ln 2-\ln(1+3)=\ln(1/2)$. They have opposite signs. Applying a sigmoid to the raw score would overstate Billing’s chance.

<!-- page -->

### 5.4 From the observed outcome to cross-entropy

Use the same rule as in the binary case. Charge the negative log of the probability of the event we observed. Why a logarithm? Suppose two outcomes have probabilities $u$ and $v$ and are **independent**, meaning that the probability of both is $uv$. Adding their penalties gives exactly the penalty for their joint outcome.

$$
-\ln u+(-\ln v)=-(\ln u+\ln v)=-\ln(uv).
$$

A probability of one costs zero. As the observed probability decreases toward zero, its loss grows without bound. The independence example motivates adding losses. We can score any individual forecast without making an independence assumption.

For a recorded index $c$, the one-hot entries satisfy $y_c=1$ and $y_k=0$ for $k\ne c$. Thus

$$
-\sum_k y_k\ln p_k
=-\left(y_c\ln p_c+\sum_{k\ne c}y_k\ln p_k\right)
=-\left(1\ln p_c+0\right)=-\ln p_c.
$$

Now substitute the softmax formula. Define $A(z)=\ln\sum_j e^{z_j}$, called the **log-sum-exp** of the scores. This name describes the operations from right to left.

$$
\begin{aligned}
\ell(z,c)&=-\ln\frac{e^{z_c}}{S}\\
&=-\bigl(\ln e^{z_c}-\ln S\bigr)\\
&=\ln S-z_c=A(z)-z_c.
\end{aligned}
$$

If all $K$ scores equal $a$, the loss is $\ln(Ke^a)-a=\ln K+a-a=\ln K$. This is the loss of a **uniform prediction**, one that splits its probability equally among all classes. It gives us a useful starting value for training.

If the outcome is drawn from a distribution $q$, its expected penalty is the average of the possible penalties with weights $q_k$.

$$
\sum_k q_k[-\ln p_k]=-\sum_k q_k\ln p_k=H(q,p).
$$

This explains the soft-target formula. It can also describe an ordinary average of one-hot losses when the $q_k$ are observed fractions of repeated labels.

<!-- page -->

### 5.5 Differentiate the log-sum-exp

We want to know how much the loss changes if we raise just one score $z_k$. In a sum over $j$, exactly one term $e^{z_j}$ depends on this score. Abbreviate the test “do these two indices match?” by the **Kronecker delta** $\delta_{jk}$. It equals 1 when $j=k$ and 0 otherwise. Thus $\partial z_j/\partial z_k=\delta_{jk}$.

Apply the exponential rule, then the logarithm rule.

$$
\begin{aligned}
\frac{\partial S}{\partial z_k}
&=\sum_j\frac{\partial e^{z_j}}{\partial z_k}
=\sum_j e^{z_j}\delta_{jk}=e^{z_k},\\
\frac{\partial A}{\partial z_k}
&=\frac{\partial\ln S}{\partial z_k}
=\frac1S\frac{\partial S}{\partial z_k}
=\frac{e^{z_k}}{S}=p_k.
\end{aligned}
$$

The gradient of log-sum-exp is precisely the probability vector. Since $\ell=A(z)-z_c$, the remaining derivative is $\partial z_c/\partial z_k=\delta_{ck}=y_k$. Therefore

$$
\boxed{\displaystyle\frac{\partial\ell}{\partial z_k}=p_k-y_k.}
$$

For the correct class this gives $p_c-1<0$. For each rival it gives $p_k>0$. In a descent step on the logits themselves, the correct score rises. Every rival falls, and the most probable rival falls farthest. The total change in the scores is zero because

$$
\sum_k(p_k-y_k)=\sum_k p_k-\sum_k y_k=1-1=0.
$$

This agrees with shift invariance. Increasing all scores at unit rate makes the derivative along that path the sum of the individual partial derivatives. A constant loss has derivative zero.

> **Return to Access.** In the opening example the reviewer picked Billing. Access had probability $1/6$, so its derivative is $1/6-0=1/6$. Lowering its score makes room for the correct answer even though Access was never the leading choice.

<!-- page -->

### 5.6 See every interaction inside softmax

For one row, define $J_{jk}=\partial p_j/\partial z_k$. The matrix $J$ is called the **Jacobian**. Its rows name the probabilities being watched. Its columns name the scores being moved. Start with $p_j=e^{z_j}S^{-1}$ and use the product rule.

$$
\begin{aligned}
J_{jk}
&=\left(\frac{\partial e^{z_j}}{\partial z_k}\right)S^{-1}
+e^{z_j}\frac{\partial S^{-1}}{\partial z_k}\\
&=e^{z_j}\delta_{jk}S^{-1}
+e^{z_j}(-S^{-2})\frac{\partial S}{\partial z_k}\\
&=\frac{e^{z_j}}S\delta_{jk}
-\frac{e^{z_j}e^{z_k}}{S^2}\\
&=p_j\delta_{jk}-p_jp_k=p_j(\delta_{jk}-p_k).
\end{aligned}
$$

At $j=k$ this is $p_k(1-p_k)>0$. At $j\ne k$ it is $-p_jp_k<0$. Sum the rows down one column to check that a change in one score redistributes probability.

$$
\sum_j J_{jk}
=\sum_j p_j\delta_{jk}-p_k\sum_j p_j
=p_k-p_k(1)=0.
$$

Now derive the hard-label gradient a second way. Of the probabilities, only $p_c$ appears explicitly in the loss. Its derivative with respect to score $k$ is the entry in row $c$ of $J$. Thus

$$
\begin{aligned}
\frac{\partial\ell}{\partial z_k}
&=\frac{d(-\ln p_c)}{dp_c}\frac{\partial p_c}{\partial z_k}\\
&=-\frac{1}{p_c}\,p_c(\delta_{ck}-p_k)\\
&=-\delta_{ck}+p_k=p_k-y_k.
\end{aligned}
$$

A tiny $p_c$ appears in one denominator and one numerator. They cancel symbolically. On a computer it is safer to evaluate the simplified answer directly. That also avoids building $K^2$ derivative entries for a result requiring only $K$ numbers.

<!-- page -->

### 5.7 Keep all the reviewers’ votes

Suppose the reviewers provide a distribution $q$ that we hold fixed while adjusting the scores. The formula $\ln p_j=z_j-A(z)$ gives

$$
\begin{aligned}
H(q,p)&=-\sum_j q_j[z_j-A(z)]\\
&=-\sum_j q_j z_j+\sum_j q_j A(z)\\
&=-\sum_j q_j z_j+A(z)\sum_j q_j\\
&=A(z)-\sum_j q_j z_j.
\end{aligned}
$$

The last line uses the fact that the target weights sum to one. We know the derivative of $A$. The remaining sum has only one term involving $z_k$.

$$
\frac{\partial H}{\partial z_k}
=p_k-\sum_j q_j\delta_{jk}=p_k-q_k.
$$

For a class with $p_k<q_k$ the derivative is negative. Gradient descent on the logits raises that score. A class with $p_k>q_k$ has the opposite sign, even if some reviewers supported it.

### Why raw counts give a different scale

Let $m_j$ be the number of votes for class $j$ and let $m=\sum_j m_j>0$ be the total number of votes. Put $q_j=m_j/m$. Then

$$
\begin{aligned}
-\sum_j m_j\ln p_j
&=-\sum_j m q_j\ln p_j=mH(q,p),\\
\frac{\partial}{\partial z_k}[mH(q,p)]
&=m(p_k-q_k)=mp_k-m_k.
\end{aligned}
$$

Dividing the total by $m$ makes this the mean reviewer loss and restores $p_k-q_k$. Skipping that division may give more influence to messages with more reviews.

For example, suppose two messages have panel sizes 2 and 8, with mean losses $a$ and $b$. Weighting each message equally gives $(a+b)/2$. Weighting each vote equally gives $(2a+8b)/10$. With $a=1,b=2$, the two averages are $1.5$ and $1.8$. Choose the unit you intend to weight equally before taking the mean.

<!-- page -->

### 5.8 Carry the errors back to the weights

Recall that $Z_{ij}$ is the score for message $i$ and class $j$. Weight $W_{rk}$ touches only column $k$. Differentiate the score formula, using $s$ as a dummy feature index. A dummy index runs through the sum and disappears once the terms have been added.

$$
\begin{aligned}
Z_{ij}&=\sum_{s=1}^d X_{is}W_{sj},\\
\frac{\partial Z_{ij}}{\partial W_{rk}}
&=\sum_{s=1}^d X_{is}\frac{\partial W_{sj}}{\partial W_{rk}}
=\sum_{s=1}^d X_{is}\delta_{sr}\delta_{jk}
=X_{ir}\delta_{jk}.
\end{aligned}
$$

The features are fixed. The only weight with derivative one is the one whose row and column both match. Use the chain rule to add the paths through all scores for message $i$.

$$
\begin{aligned}
\frac{\partial\ell_i}{\partial W_{rk}}
&=\sum_j\frac{\partial\ell_i}{\partial Z_{ij}}
             \frac{\partial Z_{ij}}{\partial W_{rk}}\\
&=\sum_j(P_{ij}-Y_{ij})X_{ir}\delta_{jk}\\
&=X_{ir}(P_{ik}-Y_{ik}).
\end{aligned}
$$

Now take the derivative of the batch mean and recognize a matrix product.

$$
\begin{aligned}
G_{rk}
&=\frac1n\sum_{i=1}^n\frac{\partial\ell_i}{\partial W_{rk}}
=\frac1n\sum_{i=1}^n X_{ir}(P_{ik}-Y_{ik})\\
&=\frac1n\sum_{i=1}^n(X^\top)_{ri}(P-Y)_{ik},\\
G&=\frac1n X^\top(P-Y).
\end{aligned}
$$

Check the shapes. A $d\times n$ matrix multiplies an $n\times K$ matrix, leaving $d\times K$, the shape of $W$. If feature $r$ is always one, the corresponding bias gradient is the mean of each column of errors. With soft targets, substitute their rows for the rows of $Y$.

<!-- page -->

### 5.9 Which weights did we learn?

Sum the gradient across classes for a particular feature $r$. Both sums are finite, so we can add over messages first or over classes first.

$$
\begin{aligned}
\sum_k G_{rk}
&=\sum_k\frac1n\sum_i X_{ir}(P_{ik}-Y_{ik})\\
&=\frac1n\sum_i X_{ir}\left(\sum_k P_{ik}-\sum_k Y_{ik}\right)\\
&=\frac1n\sum_i X_{ir}(1-1)=0.
\end{aligned}
$$

In plain gradient descent, summing a row after an update therefore gives

$$
\sum_k (W_{rk}-\eta G_{rk})
=\sum_k W_{rk}-\eta\sum_k G_{rk}=\sum_k W_{rk}.
$$

If every weight starts at zero, every row keeps a zero sum through training, apart from rounding. This will let us predict the actual matrix returned by our code.

### The same classifier in different coordinates

Pick one feature, say the first. Add the same number $a$ to all weights in its row. On message $i$, class $k$ now has score

$$
\begin{aligned}
Z'_{ik}
&=X_{i1}(W_{1k}+a)+\sum_{r=2}^d X_{ir}W_{rk}\\
&=X_{i1}W_{1k}+\sum_{r=2}^d X_{ir}W_{rk}+X_{i1}a\\
&=Z_{ik}+X_{i1}a.
\end{aligned}
$$

The extra term is the same for every class on this message, so softmax removes it. We could change infinitely many parameter settings this way without changing a single prediction.

A fitted probability distribution can be unique while the weights that express it are not. Fixing the row sums picks a representative of this family. If two feature columns are identical, their effects can also be traded against each other. Row sums alone cannot remove that second ambiguity.

> **Debugging clue.** Two implementations can reach the same probabilities from different initial row sums. Compare their score gaps or probabilities before treating different raw weight matrices as evidence of a bug.

<!-- page -->

### 5.10 Why the right probabilities minimize average loss

An input may occur many times with different labels. Let $q$ describe the true chances at that input, or the fractions in a group of identical training rows. First suppose every $q_k>0$. Is $p=q$ really the best possible forecast? The zero gradient there is a clue. We will compare its loss directly with every other choice of $p$.

For any $t>0$, define $f(t)=t-1-\ln t$. Its derivative is $1-1/t=(t-1)/t$. It is negative when $0<t<1$ and positive when $t>1$. The function decreases up to $t=1$ and increases afterward. Its minimum is $f(1)=1-1-0=0$. Rearranging $f(t)\ge0$ yields

$$
-\ln t\ge1-t,
$$

with equality only at 1. Use $t=p_k/q_k$ and multiply by the positive $q_k$. Then $-q_k\ln(p_k/q_k)\ge q_k-p_k$. Sum the inequalities.

$$
\begin{aligned}
H(q,p)-H(q,q)
&=-\sum_k q_k\ln p_k+\sum_k q_k\ln q_k\\
&=\sum_k q_k(\ln q_k-\ln p_k)\\
&=-\sum_k q_k\ln(p_k/q_k)\\
&\ge\sum_k(q_k-p_k)=1-1=0.
\end{aligned}
$$

Equality requires every $p_k/q_k=1$. The unique minimizing forecast is $p=q$. One way to realize it is $z_k=\ln q_k$. The resulting exponential weights already sum to one.

The minimum $H(q,q)=-\sum_k q_k\ln q_k$ is called the **entropy** of $q$. It is the average surprise remaining when the forecast already uses the correct distribution. If the true outcomes are equally likely among three teams, even the best forecast has expected loss $\ln 3$.

This comparison holds for a freely chosen distribution at a given input. A linear model shares weights across examples. It may lack enough freedom to match all the groups simultaneously. In Example 5 we deliberately give it that freedom so we can solve the training problem by hand.

<!-- page -->

### 5.11 What if a class never occurs?

Suppose the labels at one input have fractions $q=[3/4,1/4,0]$. When averaging recorded events only the first two labels contribute. An absent event contributes zero by convention, even when both its target and predicted probabilities are zero. The log of zero itself remains undefined.

Let $a=p_2$ be the model’s share for the absent class. With finite logits, $0<a<1$. The first two classes share $1-a$. For $k=0,1$ define $r_k=p_k/(1-a)$. Then

$$
r_0+r_1=\frac{p_0+p_1}{1-a}=\frac{1-a}{1-a}=1.
$$

Substitute $p_k=(1-a)r_k$ into the loss.

$$
\begin{aligned}
H(q,p)&=-\frac34\ln[(1-a)r_0]-\frac14\ln[(1-a)r_1]\\
&=-\left(\frac34+\frac14\right)\ln(1-a)
-\frac34\ln r_0-\frac14\ln r_1\\
&=-\ln(1-a)-\frac34\ln r_0-\frac14\ln r_1.
\end{aligned}
$$

The last two terms are minimized at $r_0=3/4,r_1=1/4$ by the two-class version of Section 5.10. The first term is positive for $a>0$ and tends to zero as $a$ approaches zero. Reducing only the third score decreases $a$ while leaving the ratio $r_0/r_1$ fixed. Thus no finite scores attain the lowest possible loss in this freely adjustable example.

For a single correct class $c$, give it score $t$ and all rivals score zero. Then

$$
\begin{aligned}
p_c&=\frac{e^t}{e^t+(K-1)}=\frac{1}{1+(K-1)e^{-t}},\\
\ell&=\ln[1+(K-1)e^{-t}].
\end{aligned}
$$

As $t$ grows, $e^{-t}$ approaches zero and the loss approaches $\ln1=0$. Once $t>0$, the winning class never changes. A decreasing training loss can coexist with fixed training accuracy and ever larger score gaps.

<!-- page -->

### 5.12 Compute log probabilities before rounding destroys them

A computer represents a real number using a finite set of values called **floating-point numbers**. A result too large in magnitude to store can cause **overflow**. A tiny nonzero magnitude can lose precision or round to zero through **underflow**. In ordinary 64-bit arithmetic, $e^{1000}$ overflows while $e^{-1000}$ rounds to zero.

Let $m=\max_j z_j$ and $s_j=z_j-m$. All $s_j\le0$ and at least one is zero. Put $D=\sum_j e^{s_j}$. Each term is at most one, and one term equals one, so $1\le D\le K$. Factor out the largest exponential symbolically.

$$
\begin{aligned}
S&=\sum_j e^{m+s_j}=\sum_j e^m e^{s_j}=e^m D,\\
A(z)&=\ln(e^m D)=m+\ln D,\\
\ln p_k&=z_k-A(z)=z_k-(m+\ln D)\\
&=(z_k-m)-\ln D=s_k-\ln D,\\
\ell&=-\ln p_c=\ln D-s_c.
\end{aligned}
$$

Computing all the $\ln p_k$ together this way is called **log-softmax**. To report a probability, take the exponential of the corresponding log probability. For the loss, read the log probability directly and change its sign.

### Why the order of subtraction matters

Suppose three scores are all $10^{16}$, so the correct loss is $\ln 3\approx1.098612$. Around $10^{16}$, neighboring 64-bit floating-point values are 2 units apart. Adding $\ln 3$ to this maximum rounds the sum to $10^{16}+2$. Subtracting the original score then gives 2. Instead, first compute $s_c=10^{16}-10^{16}=0$, then $\ln D-s_c=\ln3$.

This shift protects the exponential calculation. It cannot recover a gap erased when scores were first stored, or preserve every tiny correction when a sum rounds to one. If an application needs a very small loss precisely, separate one maximal term and evaluate $\ln(1+u)$ for the sum $u$ of the remaining weights using a function such as `np.log1p(u)`. That function is designed to keep small $u$ from being lost in the addition.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy — two messages with the same loss

**Question.** The duplicate-charge message has scores $[\ln 2,0,\ln 3]$. Billing is correct. A second message has scores $[-4,-4,-4]$ and the reviewer picks Delivery. Find each decision, the accuracy and the mean loss. Can the loss be the same when the two forecasts look so different?

**Step 1. Turn the first row into probabilities.** Start with the exponential weights. Their total is $e^{\ln 2}+e^0+e^{\ln 3}=2+1+3=6$.

| Team | Score | Weight | Probability | Target |
|:--|--:|--:|--:|--:|
| Billing | $\ln 2$ | 2 | $2/6=1/3$ | 1 |
| Access | 0 | 1 | $1/6$ | 0 |
| Delivery | $\ln 3$ | 3 | $3/6=1/2$ | 0 |

Delivery wins. The reviewer picked index 0. Select the probability at that index. The first loss is $-\ln(2/6)=-\ln(1/3)=\ln 3$.

**Step 2. Score the tie.** The second row has three equal weights. For each class,

$$
p_k=\frac{e^{-4}}{e^{-4}+e^{-4}+e^{-4}}
=\frac{e^{-4}}{3e^{-4}}=\frac13.
$$

Our tie rule chooses index 0, Billing. The reviewer picked index 2. The second loss is $-\ln(1/3)=\ln 3$.

**Step 3. Average.** Both decisions are wrong. The accuracy is $0/2=0$. The average loss is

$$
L=\frac{\ln 3+\ln 3}{2}=\ln 3\approx1.098612.
$$

The forecasts agree on the probability assigned to their respective correct answers. That is the only number the hard-label loss needs from each row. A different tie rule could change accuracy here without changing either loss.

**Sanity check.** The first row’s winning share is $1/2$. Using it would give $\ln 2$, rewarding the model for a prediction the reviewer rejected. Always look up the observed class.

<!-- page -->

### Example 2 · Easy to medium — a confident mistake

**Question.** Two routers handle three messages. The correct teams are Billing, Access and Delivery in that order. Both routers get two correct. Which has lower mean loss?

| Row | Router A probabilities | Router B probabilities |
|--:|:--|:--|
| 1 | $[0.80,0.10,0.10]$ | $[0.60,0.20,0.20]$ |
| 2 | $[0.10,0.80,0.10]$ | $[0.20,0.60,0.20]$ |
| 3 | $[0.98,0.01,0.01]$ | $[0.50,0.20,0.30]$ |

**Step 1. Find the probability assigned to each correct class.** Both routers choose Billing, Access, Billing. In the first row take entry 0, in the second entry 1 and in the third entry 2. This gives $[0.8,0.8,0.01]$ for A and $[0.6,0.6,0.3]$ for B.

**Step 2. Compare products.** Adding log probabilities is the same as taking the log of their product. The minus sign means a larger product gives a smaller loss.

$$
\begin{aligned}
L_A&=-\frac{\ln0.8+\ln0.8+\ln0.01}{3}\\
&=-\frac13\ln(0.8\cdot0.8\cdot0.01)
=-\frac13\ln(0.0064)\approx1.683819,\\
L_B&=-\frac{\ln0.6+\ln0.6+\ln0.3}{3}\\
&=-\frac13\ln(0.6\cdot0.6\cdot0.3)
=-\frac13\ln(0.108)\approx0.741875.
\end{aligned}
$$

**Step 3. Find the break-even point.** Suppose A could change the last probability for Delivery to $u$, taking the difference from Billing. To tie B we require equal products, because the logarithm is strictly increasing.

$$
0.8^2u=0.108,\qquad 0.64u=0.108,\qquad
u=\frac{0.108}{0.64}=0.16875.
$$

Then Billing gets $1-0.01-0.16875=0.82125$ and remains the winner. A could tie B’s loss while still making the very same error. For a long batch use a sum of logs in software. Multiplying thousands of fractions first could round the product to zero.

<!-- page -->

### Example 3 · Medium — correct the duplicate charge

**Question.** Treat the first message’s scores as three adjustable numbers. How much does each change if we take one step with learning rate $\eta=0.6$? Will Billing win?

**Step 1. Compute the derivatives.** The one-hot target is $[1,0,0]$. Subtract it from the probabilities of Example 1.

$$
g=p-y=[1/3-1,1/6-0,1/2-0]=[-2/3,1/6,1/2].
$$

The sum $-4/6+1/6+3/6=0$ checks out. Multiply each derivative by $-0.6$ to get the changes $[0.4,-0.1,-0.3]$.

**Step 2. Move all scores together.** Write $z'$ for the new vector.

$$
\begin{aligned}
z'&=[\ln2+0.4,0-0.1,\ln3-0.3]\\
&\approx[1.093147,-0.100000,0.798612].
\end{aligned}
$$

Billing now has the largest score. Its gap over Delivery went from $\ln(2/3)\approx-0.405465$ to $\ln(2/3)+0.4+0.3\approx0.294535$.

**Step 3. Recompute the shares.** Use the unrounded scores in the exponential.

| Team | Weight | Share of total |
|:--|--:|--:|
| Billing | $2e^{0.4}\approx2.983649$ | $0.488247$ |
| Access | $e^{-0.1}\approx0.904837$ | $0.148068$ |
| Delivery | $3e^{-0.3}\approx2.222455$ | $0.363684$ |

The total is about $6.110941$. Dividing $2.983649$ by this total gives the new Billing probability. Its loss is about $-\ln(0.488247)=0.716934$, down from $1.098612$.

**What changed?** Access gave up some probability, even though it was never chosen. Billing wins with less than half the probability because each rival has a smaller share. Requiring an absolute majority would leave this message waiting. With the rule “choose the largest,” the new decision is correct.

<!-- page -->

### Example 4 · Medium to hard — predict a small change

**Question.** At the original score vector of Example 1, how fast does each share change when we increase just the Billing score? Can the derivative predict what happens if we double the number of Billing tickets?

**Step 1. Read the Billing column of the Jacobian.** The changed score has index 0. Use $J_{j0}=p_j(\delta_{j0}-p_0)$ and $p_0=1/3$.

$$
\begin{aligned}
J_{00}&=(1/3)(1-1/3)=2/9,\\
J_{10}&=(1/6)(0-1/3)=-1/18,\\
J_{20}&=(1/2)(0-1/3)=-1/6.
\end{aligned}
$$

In eighteenths these are $4,-1,-3$. For a tiny increase, Delivery gives up three times as much probability as Access. Their original ratio was three to one.

**Step 2. Use a nearby point.** A derivative gives the slope at the starting point. To approximate the change, multiply it by the score increment $h$. This is called a **linear approximation**. With $h=0.09$, the predicted changes are $[0.020,-0.005,-0.015]$.

$$
p_{\text{approx}}\approx[0.353333,0.161667,0.485000].
$$

An exact calculation for any $h$ replaces the first weight 2 by $2e^h$ and keeps the other weights 1 and 3. At $h=0.09$ this gives

$$
p_{\text{exact}}=\frac{[2e^{0.09},1,3]}{2e^{0.09}+4}
\approx[0.353624,0.161594,0.484782].
$$

**Step 3. Try the much larger increment $h=\ln 2$.** The straight-line estimate for Billing is $1/3+(2/9)\ln2\approx0.487366$. The exact share is $4/(4+1+3)=0.5$. The local slope changes along the way. For the full update we should compute softmax again.

**A second check.** The loss derivative for Billing is $-2/3$. Dividing the probability slope $2/9$ by the old share $1/3$ and changing the sign gives $-(2/9)/(1/3)=-2/3$, as predicted by the log rule.

<!-- page -->

### Example 5 · Hard — solve the entire training problem

**Question.** Each training message contains exactly one of three cue words. Let $x$ indicate that word by placing a one at its position and zeros elsewhere. Can we predict the best probabilities, a zero-row-sum weight matrix, its loss and the first training update before fitting anything?

| Cue | Feature row | Billing | Access | Delivery |
|:--|:--|--:|--:|--:|
| invoice | $[1,0,0]$ | 8 | 2 | 2 |
| password | $[0,1,0]$ | 2 | 8 | 2 |
| parcel | $[0,0,1]$ | 2 | 2 | 8 |

**Step 1. See what can be fit independently.** There are $12+12+12=36$ messages. We use $Z=XW$ with three features, three teams and no extra intercept. For an invoice, its class $k$ score is

$$
1 W_{1k}+0 W_{2k}+0 W_{3k}=W_{1k}.
$$

The other two feature rows similarly select weight rows 2 and 3. We can choose each row of scores independently. All messages with the same cue get the same forecast.

**Step 2. Turn counts into the minimizing probabilities.** Suppose the invoice row predicts $p$. Its average loss over the 12 invoices is

$$
\frac{-8\ln p_0-2\ln p_1-2\ln p_2}{12}
=-\frac23\ln p_0-\frac16\ln p_1-\frac16\ln p_2.
$$

This is cross-entropy with $q=[2/3,1/6,1/6]$. Section 5.10 shows that it is minimized uniquely at $p=q$. For the other cues, the largest count moves to a different column. The matrix of optimal probabilities, one row per cue, is therefore

$$
P_*=\frac16
\begin{bmatrix}
4&1&1\\1&4&1\\1&1&4
\end{bmatrix}.
$$

The asterisk marks an optimal choice. Each class occurs at least twice in every group, so all these shares can be obtained with finite scores. Minimizing each group separately minimizes their equally weighted average.

<!-- page -->

### Example 5 continued · Recover weights and loss

**Step 3. Turn probabilities into score gaps.** In the first row Billing is four times as probable as either rival. The rivals are equally probable. Call their common score $b$ and Billing’s score $a$. The log-ratio condition requires $a-b=\ln4$. Starting at zero and using plain gradient descent keeps each row sum at zero. Thus

$$
\begin{aligned}
a+2b&=0,\qquad a=b+\ln4,\\
b+\ln4+2b&=0,\qquad 3b=-\ln4,\\
b&=-\frac13\ln4,\qquad
a=-\frac13\ln4+\ln4=\frac23\ln4.
\end{aligned}
$$

Place $a$ at the most frequent team for each cue and $b$ everywhere else.

$$
W_*=\frac{\ln4}{3}
\begin{bmatrix}
2&-1&-1\\
-1&2&-1\\
-1&-1&2
\end{bmatrix}.
$$

The first row is approximately $[0.924196,-0.462098,-0.462098]$. Subtracting $b$ from that entire row gives $[\ln4,0,0]$, whose exponential weights $[4,1,1]$ indeed give the desired shares.

**Step 4. Calculate the fitted loss.** The most frequent team is correct for $3(8)=24$ messages. Each costs $-\ln(2/3)=\ln(3/2)$. Each of the other $36-24=12$ messages costs $-\ln(1/6)=\ln6$. Therefore

$$
\begin{aligned}
L_*&=\frac{24\ln(3/2)+12\ln6}{36}\\
&=\frac23\ln(3/2)+\frac13\ln6\\
&\approx\frac23(0.405465)+\frac13(1.791759)
\approx0.867563.
\end{aligned}
$$

The best training accuracy with one decision per cue is $24/36=2/3$. Even the optimal forecast leaves 12 routing errors. There is no way to tell two invoices apart using only the cue. Better features could change that limit.

<!-- page -->

### Example 5 continued · Calculate the first step

**Step 5. Start at zero.** Every class gets probability $1/3$, giving mean loss $\ln3$. In the first row of $X^\top(P-Y)$ only the 12 invoices contribute. The other messages have a zero in this feature. Sum the 12 predicted rows and subtract the observed counts.

$$
\begin{aligned}
12[1/3,1/3,1/3]-[8,2,2]
&=[4,4,4]-[8,2,2]=[-4,2,2].
\end{aligned}
$$

The password row gives $[4,4,4]-[2,8,2]=[2,-4,2]$. The parcel row gives $[4,4,4]-[2,2,8]=[2,2,-4]$. The loss is a mean over all 36 messages, so divide all rows by 36. With rate $\eta=1$,

$$
\begin{aligned}
G_0&=\frac1{36}
\begin{bmatrix}
-4&2&2\\2&-4&2\\2&2&-4
\end{bmatrix},\\
W_1&=0-1G_0=\frac1{18}
\begin{bmatrix}
2&-1&-1\\-1&2&-1\\-1&-1&2
\end{bmatrix}.
\end{aligned}
$$

**Step 6. Predict the improvement.** The first row’s gap is $2/18-(-1/18)=1/6$. Shift the two smaller scores to zero. The exponential weights become $[e^{1/6},1,1]$. Set $D_1=e^{1/6}+2\approx3.181360$. The leading probability is $e^{1/6}/D_1\approx0.371338$, and the two others are each $1/D_1\approx0.314331$. In each group, eight labels receive the first probability and four receive the second.

$$
\begin{aligned}
L_1&=\frac{8(\ln D_1-1/6)+4\ln D_1}{12}\\
&=\ln D_1-\frac{8}{72}=\ln D_1-\frac19\approx1.046198.
\end{aligned}
$$

One step already gives the final training decisions. The later steps reduce the loss from about $1.046198$ toward $0.867563$ by adjusting confidence. In the mini project we will check whether that confidence travels well to new messages.

<!-- page -->

### Example 6 · Hard — rescue a loss of 2,000 nats

**Question.** A model outputs $[1000,0,-1000]$. The reviewer names Delivery. A program prints probabilities $[1,0,0]$. Is the loss infinite? What learning signal is left?

**Step 1. Avoid the largest exponential.** The maximum is $m=1000$. Subtract it to get $s=[0,-1000,-2000]$. The safe sum is

$$
D=e^0+e^{-1000}+e^{-2000}=1+e^{-1000}+e^{-2000}.
$$

In exact arithmetic both tiny contributions are positive. In 64-bit arithmetic they round to zero. The stored sum is 1.

**Step 2. Keep the true score.** The class is $c=2$. Use the log probability before exponentiating.

$$
\begin{aligned}
\ln p_2&=s_2-\ln D=-2000-\ln D,\\
\ell&=-\ln p_2=2000+\ln D\approx2000.
\end{aligned}
$$

The exact loss is slightly more than 2,000. The rounded value 2,000 is an excellent approximation. Computing the logarithm of the displayed zero would incorrectly suggest an infinite penalty. Even replacing zero with $10^{-12}$ would give only $12\ln10\approx27.631$, a very different lesson for the model.

**Step 3. Check the gradient.** Use the rounded probabilities in the simplified gradient.

$$
p-y\approx[1,0,0]-[0,0,1]=[1,0,-1].
$$

The class with essentially no predicted chance still receives a strong correction. The positive derivative on Billing will lower its score. The negative derivative on Delivery will raise its score.

**Step 4. Change only the reviewer’s choice.** If the label had been Billing, the loss would be $\ln D-0=\ln D$, which rounds to zero here. Subtracting that loss from the Delivery loss gives $2000+\ln D-\ln D=2000$, exactly the gap between the two scores. This identity checks our result without evaluating any tiny exponential.

<!-- page -->

## 7. Python · Train a three-team router

### 7.1 NumPy from scratch · Work along the class axis

Run the Python blocks in order in one notebook. Only NumPy and the CPU version of PyTorch are needed. The messages are synthetic. We will use 64-bit floating-point numbers so we can compare small differences. Use NumPy arrays for features and weights. The NumPy score and label helpers also accept numeric lists.

A **shape** lists the lengths of the dimensions of an array. For scores we require shape `(n, K)`, even for one message. An **axis** is one of those dimensions. Rows run down axis 0 and the class entries vary along axis 1. A reduction such as `max` combines entries along one axis. With `keepdims=True` the row maximum stays in a column of shape `(n, 1)`. **Broadcasting** lets NumPy subtract that one number from every class in the corresponding row.

```python
import numpy as np

def log_probs(scores):
    z = np.asarray(scores)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] < 2:
        raise ValueError("Expected a nonempty (n, K), K >= 2")
    if z.dtype.kind not in "iuf":
        raise TypeError("Use real numeric scores")
    z = z.astype(np.float64)
    if not np.isfinite(z).all():
        raise ValueError("Scores must be finite")
    with np.errstate(over="raise", under="ignore"):
        s = z - z.max(axis=1, keepdims=True)
        total = np.exp(s).sum(axis=1, keepdims=True)
        return s - np.log(total)
```

The letters `iuf` allow signed integers, unsigned integers and real floating-point values. Converting before subtraction prevents unsigned integers from wrapping around when a difference is negative. `np.isfinite` rejects infinities and the special value NaN, meaning “not a number.”

An exponential rounding down to zero is allowed here. At least one exponential per row is 1. If the difference of two finite scores itself exceeds the number range, the subtraction raises an error. The original score gaps must also survive conversion to floating point. For example, the integers $2^{63}$ and $2^{63}+1$ become the same number when converted to this format.

<!-- page -->

### 7.2 NumPy · Read the loss before exponentiating

Pass one integer class index per row. NumPy accepts negative indices as positions counted from the end. Here they would silently turn a missing label of $-1$ into Delivery. Check the range first.

```python
def row_results(scores, labels):
    lp = log_probs(scores)
    n, K = lp.shape
    c = np.asarray(labels)
    if c.shape != (n,) or c.dtype.kind not in "iu":
        raise ValueError("Use one integer label per row")
    if (c < 0).any() or (c >= K).any():
        raise ValueError("Class index out of range")
    rows = np.arange(n)
    losses = -lp[rows, c]
    p = np.exp(lp)
    errors = p.copy()
    errors[rows, c] -= 1
    return p, losses, errors
```

`np.arange(n)` supplies row positions starting at zero. Pairing its entries with the entries of `c` selects exactly one column per row. Subtracting one there implements $P-Y$ without allocating the matrix $Y$. We copy `p` so the returned probabilities stay intact.

```python
Z0 = np.log([[2., 1., 3.], [1., 1., 1.]])
p0, loss0, e0 = row_results(Z0, [0, 2])
print(p0.round(6))
print(loss0.round(6))
print(e0.round(6))
np.testing.assert_allclose(p0.sum(axis=1), 1)
np.testing.assert_allclose(e0.sum(axis=1), 0, atol=1e-15)
```

Expected output

```text
[[0.333333 0.166667 0.5     ]
 [0.333333 0.333333 0.333333]]
[1.098612 1.098612]
[[-0.666667  0.166667  0.5     ]
 [ 0.333333  0.333333 -0.666667]]
```

Both answers put one third on the correct class. Only the first answer gives Delivery more probability than either alternative. The two error vectors tell the training loop which scores to adjust.

<!-- page -->

### 7.3 NumPy · Try to break the calculation

A useful check should fail for a plausible mistake. In the first row below, taking the logarithm of a rounded probability would fail. In the second, adding a huge maximum back too soon would erase the entire loss.

```python
huge = np.array([[1000., 0., -1000.], [1e16]*3])
ph, lh, eh = row_results(huge, [2, 1])
print(ph.round(6))
print(lh.round(6))
np.testing.assert_allclose(lh, [2000, np.log(3)])
np.testing.assert_allclose(eh[0], [1, 0, -1])

shift = np.array([[20.], [-50.]])
np.testing.assert_allclose(log_probs(Z0 + shift),
                           log_probs(Z0), atol=1e-14)
np.testing.assert_allclose(log_probs(Z0[:1]),
                           log_probs(Z0)[:1])
```

Expected output

```text
[[1.       0.       0.      ]
 [0.333333 0.333333 0.333333]]
[2.000000e+03 1.098612e+00]
```

The final check asks if removing an unrelated message changes the first message’s forecast. A calculation that divides by a sum across the whole batch will fail this test. The shift check uses small enough offsets to preserve the gaps to within rounding error.

### 7.4 NumPy · Build the inbox

Use one observed cue per message. A cue is a word selected from the subject by a fixed rule. Our toy inbox always has exactly one of “invoice,” “password” and “parcel.” Encode which word appears using a row of the identity matrix, a square matrix with ones on its main diagonal and zeros elsewhere.

| Cue | Features | Billing | Access | Delivery |
|:--|:--|--:|--:|--:|
| invoice | $(1,0,0)$ | 8 | 2 | 2 |
| password | $(0,1,0)$ | 2 | 8 | 2 |
| parcel | $(0,0,1)$ | 2 | 2 | 8 |

These are the training counts from Example 5. A cue selects a row of weights. A team selects a column. Their numbers happen to agree for the most frequent pairs in this example. The input and the label still describe different facts.

<!-- page -->

### 7.5 NumPy · Expand the counts and compute the gradient

`np.repeat` copies each item the stated number of times. First repeat the cue’s feature row once for every message with that cue. Then expand its three class counts into a list of team indices. `np.concatenate` joins those lists in cue order.

```python
def inbox(counts):
    a = np.asarray(counts)
    if a.shape != (3, 3) or a.dtype.kind not in "iu":
        raise ValueError("Use a 3 by 3 integer count table")
    if (a < 0).any() or not a.any():
        raise ValueError("Need nonnegative counts and some mail")
    a = a.astype(np.int64)
    X = np.repeat(np.eye(3), a.sum(axis=1), axis=0)
    c = np.concatenate([np.repeat(np.arange(3), row)
                        for row in a])
    return X, c

X, c = inbox([[8, 2, 2], [2, 8, 2], [2, 2, 8]])
print(X.shape, c.shape)
print(X[11], X[12])
print(c[:14])
```

Expected output

```text
(36, 3) (36,)
[1. 0. 0.] [0. 1. 0.]
[0 0 0 0 0 0 0 0 1 1 2 2 0 0]
```

The last invoice has target 2. The first password message has target 0. Look at the boundary between Python positions 11 and 12 to see why the order matters.

```python
def objective(X, c, W):
    _, losses, errors = row_results(X @ W, c)
    return losses.mean(), X.T @ errors / len(c)

start = np.zeros((3, 3))
initial, g = objective(X, c, start)
print(round(float(initial), 6))
print((9*g).round(6))
```

Expected output

```text
1.098612
[[-1.   0.5  0.5]
 [ 0.5 -1.   0.5]
 [ 0.5  0.5 -1. ]]
```

`@` performs matrix multiplication. `X.T` exchanges rows and columns. Each diagonal derivative is negative, so subtracting the gradient will raise the three scores for the most common destinations.

<!-- page -->

### 7.6 NumPy · Check every partial derivative

A **central difference** estimates a derivative by moving a little in both directions. If we increase one weight by $h$ and decrease it by $h$ in a separate copy, the distance between the two settings is $2h$. Divide the loss difference by that distance. A very large step measures a long slope. A very small one can subtract numbers rounded to the same value.

Use three features and **two** classes in this test. A transpose in the wrong place is harder to see when all matrices are square. `np.ndindex` visits every pair of weight positions. The function `assert_allclose` raises an error when a discrepancy exceeds the allowed tolerance. With relative tolerance `rtol=0`, the comparison uses only absolute tolerance `atol`.

```python
def central_difference(X, c, W, h=1e-5):
    estimate = np.empty_like(W, dtype=float)
    for pos in np.ndindex(W.shape):
        step = np.zeros_like(estimate)
        step[pos] = h
        high = objective(X, c, W + step)[0]
        low = objective(X, c, W - step)[0]
        estimate[pos] = (high - low) / (2*h)
    return estimate

A = np.array([[1., 2., 0.], [1., -1., 1.],
              [1., 0., 3.], [1., 1., 1.]])
b = np.array([1, 1, 0, 1])
V = np.array([[0.1, -0.2], [0.4, 0.3], [-0.1, 0.5]])
_, analytic = objective(A, b, V)
numeric = central_difference(A, b, V)
np.testing.assert_allclose(analytic, numeric,
                           rtol=0, atol=1e-9)
print(analytic.round(6))
```

Expected output

```text
[[ 0.164091 -0.164091]
 [ 0.323443 -0.323443]
 [-0.400311  0.400311]]
```

The leading column of ones gives each class its own intercept. Because the two score errors on each message sum to zero, the two columns of this gradient must be opposites. The numerical check also tests the magnitude.

<!-- page -->

### 7.7 NumPy · Fit the weights

Start all nine weights at zero. At each step, evaluate the derivatives on all 36 messages at the current weights. Take a step of size one. A **checkpoint** here is a copy of the weight matrix at one stage of training. We keep the whole short history to compare two implementations.

```python
def fit_np(X, c, W0, steps=500, rate=1.0):
    W = W0.astype(float, copy=True)
    path = [W.copy()]
    for _ in range(steps):
        _, grad = objective(X, c, W)
        W -= rate * grad
        path.append(W.copy())
    return np.stack(path)

path = fit_np(X, c, start)
W = path[-1]
expected = np.log(4) * (np.eye(3) - 1/3)
np.testing.assert_allclose(W, expected, rtol=0, atol=1e-10)
np.testing.assert_allclose(path[1], -g)
first = objective(X, c, path[1])[0]
np.testing.assert_allclose(first, np.log(2+np.exp(1/6))-1/9)
np.testing.assert_allclose(path.sum(axis=2), 0, atol=1e-13)
print(path.shape)
print(W.round(6))
print(np.exp(log_probs(W)).round(6))
print(round(float(objective(X, c, W)[0]), 6))
```

Expected output

```text
(501, 3, 3)
[[ 0.924196 -0.462098 -0.462098]
 [-0.462098  0.924196 -0.462098]
 [-0.462098 -0.462098  0.924196]]
[[0.666667 0.166667 0.166667]
 [0.166667 0.666667 0.166667]
 [0.166667 0.166667 0.666667]]
0.867563
```

`np.stack` adds a new axis in front. Position 0 holds the initial matrix and position 500 the fitted matrix. Axis 2 now runs over the teams. Summing there checks the zero row sums predicted by the derivation.

Passing `W` directly into `log_probs` works here because one example of each cue in order gives $X=I$, the identity matrix. Then $I W=W$. For general features use `log_probs(X @ W)`.

<!-- page -->

### 7.8 PyTorch from scratch · Build the same loss

A **tensor** is PyTorch’s array type. We use `torch.float64` for scores and `torch.long` for integer targets. Here we assume checked inputs. Validate the labels as in Section 7.2 before converting. A negative index would count backward, and a column of labels could broadcast into an entire grid. `dim` plays the role of `axis`. The suffix `.values` selects the maximum values from the values and positions returned by `max`.

```python
import torch
import torch.nn.functional as F

def real(a):
    return torch.as_tensor(a, dtype=torch.float64)

def indices(a):
    return torch.as_tensor(a, dtype=torch.long)

def log_probs_t(z):
    s = z - z.max(dim=1, keepdim=True).values
    return s - s.exp().sum(dim=1, keepdim=True).log()

def losses_t(z, target):
    rows = torch.arange(len(z), device=z.device)
    return -log_probs_t(z)[rows, target]

zt = real(np.vstack((Z0, huge))).requires_grad_()
ct = indices([0, 2, 2, 1])
custom = losses_t(zt, ct)
builtin = F.cross_entropy(zt, ct, reduction="none")
torch.testing.assert_close(custom, builtin)
print(custom.detach().numpy().round(6))
```

Expected output

```text
[1.098612e+00 1.098612e+00 2.000000e+03 1.098612e+00]
```

`requires_grad_()` asks PyTorch to record operations so it can work backward to derivatives. `detach()` gives a view outside that recording, suitable for printing as a CPU NumPy array. We do not modify the view.

The built-in function takes raw scores. Its default returns the mean for the present unweighted examples. With `reduction="none"` it returns one loss per message. This lets us check each answer independently, including the two difficult rows.

<!-- page -->

### 7.9 PyTorch · Check the error at a tie

**Automatic differentiation** uses the chain rule on recorded operations. `torch.autograd.grad` returns the requested derivatives as a tuple. The trailing comma in `manual_g,` unpacks its single entry.

```python
manual_g, = torch.autograd.grad(custom.sum(), zt)
library_g, = torch.autograd.grad(builtin.sum(), zt)
expected_g = real(np.vstack((e0, eh)))
torch.testing.assert_close(manual_g, expected_g)
torch.testing.assert_close(library_g, expected_g)
print(manual_g[1].numpy().round(6))
```

Expected output

```text
[ 0.333333  0.333333 -0.666667]
```

The sum asks for the unaveraged row derivatives. Each row depends only on its own scores. Taking the mean would divide every entry by four. Two independent computations used the same input tensor, so each derivative call can discard its own recorded operations.

**What about the maximum?** At equal largest scores the maximum by itself has no unique derivative. Suppose the software passes its contribution to one of the tied entries. Let $a_k$ denote the derivative it uses for the row maximum with respect to $z_k$. The shifted entry $s_j=z_j-m$ then contributes $\delta_{jk}-a_k$. For one label, let $g_j=p_j-y_j$. The full derivative through the shifted loss is

$$
\begin{aligned}
\sum_j g_j(\delta_{jk}-a_k)
&=\sum_j g_j\delta_{jk}-a_k\sum_j g_j\\
&=g_k-a_k(1-1)=g_k.
\end{aligned}
$$

The dependence on the choice cancels in exact arithmetic. The loss as a function of the original scores is smooth. Its formula in Section 5 used only exponentials, addition, subtraction and a logarithm of a strictly positive sum. The shift was a computational convenience.

The tie in the second row is intentional. A tie can have a well-defined loss derivative even while the identity of the winning class is sensitive to tiny changes.

<!-- page -->

### 7.10 PyTorch · Train and compare all checkpoints

Use the built-in loss in the training loop. `backward()` adds derivatives into the gradient field on the weights. Setting `wt.grad` to `None` clears the prior result. `no_grad()` lets us update the weights without recording the update as part of the next prediction.

```python
def fit_t(X, c, W0, steps=500, rate=1.0):
    xt, ct = real(X), indices(c)
    wt = real(W0).clone().requires_grad_()
    saved = [wt.detach().clone()]
    for _ in range(steps):
        wt.grad = None
        loss = F.cross_entropy(xt @ wt, ct)
        loss.backward()
        with torch.no_grad():
            wt -= rate * wt.grad
            saved.append(wt.clone())
    return torch.stack(saved).numpy()

threads = torch.get_num_threads()
torch.set_num_threads(1)
try:
    path_t = fit_t(X, c, start)
finally:
    torch.set_num_threads(threads)

np.testing.assert_allclose(path_t, path, rtol=0, atol=1e-12)
np.testing.assert_allclose(start, 0)
print(path_t.shape, path_t[-1, 0].round(6))
```

Expected output

```text
(501, 3, 3) [ 0.924196 -0.462098 -0.462098]
```

`clone()` copies storage. Without a copy, saved tensors could all end up reflecting the final change. The loop uses one CPU thread for these tiny products and restores the old setting even if a check fails.

We now have three checks with different strengths. The exact solution tests where training ends. Finite differences test six individual slopes for a different problem. The paired histories test the path, which depends on the signs, the averaging convention and when the gradients are cleared.

<!-- page -->

### 7.11 PyTorch · A target distribution and an input mistake

Suppose two of three reviewers prefer Billing and the other prefers Delivery. Giving them equal weight produces the target $(2/3,0,1/3)$. Use a floating-point tensor with one entry per class. For this interface we must check that each row is a valid distribution ourselves.

```python
q = real([[2/3, 0, 1/3]])
z = real(Z0[:1]).clone().requires_grad_()
assert q.shape == z.shape and torch.isfinite(q).all()
assert (q >= 0).all()
torch.testing.assert_close(q.sum(1), real([1.]))
soft_loss = F.cross_entropy(z, q)
by_hand = -(q * log_probs_t(z)).sum(1).mean()
torch.testing.assert_close(soft_loss, by_hand)
dq_z, = torch.autograd.grad(soft_loss, z)
torch.testing.assert_close(dq_z, real(p0[:1]) - q)
print(round(soft_loss.item(), 6), dq_z.numpy().round(6))
```

Expected output

```text
0.963457 [[-0.333333  0.166667  0.166667]]
```

`.item()` extracts one ordinary Python number. The derivative here is with respect to the scores, holding the reviewers’ distribution fixed.

Now give the same hard target to two calls. One gets the raw scores. The other gets probabilities that the function will treat as fresh scores.

```python
raw = real([[8., 0., 0.]])
label = indices([0])
once = F.cross_entropy(raw, label)
twice = F.cross_entropy(raw.softmax(dim=1), label)
print(round(once.item(), 6), round(twice.item(), 6))
```

Expected output

```text
0.000671 0.551871
```

A first probability near $(1,0,0)$ becomes scores near $(1,0,0)$ in the second call. Their softmax gives the first class only $e/(e+2)\approx0.576$. Both calls return a finite number. Only the first scores the intended forecast.

<!-- page -->

## 8. Common mistakes

### Choosing the wrong question or label

**Using one softmax for overlapping tags.** “Mentions payment” and “mentions shipping” can both be true. Write down a message with both tags. If the desired output is $[1,1]$, a two-way softmax cannot represent it. Give each tag a binary prediction. If the label is the first responsible team, enforce the single choice at labeling time.

**Applying independent sigmoids to competing teams.** At three zero scores each sigmoid reports $1/2$. Their sum is $3/2$. For a single destination the equal starting forecast is $[1/3,1/3,1/3]$. Use one shared normalization.

**Selecting the winning probability to compute the loss.** The winner is the model’s proposal. The loss must read the reviewer’s answer. In Example 6 the wrong lookup would replace a loss near 2,000 with one near zero. Test a case where the correct class is last in the ranking.

**Changing the meaning of a column.** A label of 1 means Access only because we chose that mapping. If a loader sorts names alphabetically, it will place Access at 0 and Billing at 1. All shapes and row sums still look valid. Store the class order with the weights and check one known example of each label before training.

### Trusting a number because the program ran

**Normalizing down a batch.** With shape `(n, K)` the class axis is 1. In a one-message batch, a softmax over axis 0 returns a one in every column. Test row sums and check that adding another unrelated row leaves the first unchanged.

**Confusing shapes that contain the same number of entries.** In NumPy a label array of shape `(n, 1)` paired with a row index of shape `(n,)` can produce `(n, n)` selections. For example, two row indices `[0, 1]` and two column indices arranged vertically form four pairs. We want two pairs. Check `c.shape == (n,)` before indexing.

**Feeding probabilities into a loss that expects logits.** PyTorch’s `F.cross_entropy` computes the log-softmax internally. Feeding in a probability vector runs it through softmax again. Section 7.11 showed how an almost certain correct forecast can acquire a loss above half a nat this way.

<!-- page -->

### Losing the scale or the evidence

**Taking logs too late.** Use the shifted log probabilities to compute the loss. Clipping a reported probability up to a fixed lower bound sets an artificial ceiling on the penalty. If you then use the gradient $p-y$, it may no longer be the derivative of the loss you reported.

**Forgetting to average or averaging twice.** A sum and a mean have gradients differing by the batch size. Duplicate every row and label. A correctly computed unweighted mean loss and its gradient stay fixed because both the numerator and denominator double. The sum doubles.

**Treating votes as a distribution without dividing by the total.** Votes $[2,1,1]$ should become $[1/2,1/4,1/4]$ for a mean over four voters. A correct shape does not guarantee a valid distribution. Check that all entries are finite, nonnegative and sum to one in each row.

**Checking a gradient with a changing target.** If the label or input changes between the two loss calls in a finite difference, the numerator measures more than the effect of the weight. Freeze the batch, the labels and all other weights. Compare the same mean loss both times.

### Reading too much into a fit

**Expecting unique raw scores.** The logits $[0,1,2]$ and $[100,101,102]$ encode the same shares. Compare score differences when checking two implementations. For a fixed row order and matching features, compare predicted probabilities directly.

**Treating confidence as evidence of accuracy.** For a single prediction, **confidence** here means the largest reported probability. A model can report 0.99 and be wrong. To evaluate a claim such as “80 percent confident,” collect many comparable predictions and count how often the top choice was correct.

**Tuning on the final evaluation set.** Data used to choose a setting are validation data. If you keep adjusting the setting after seeing the test results, the reported test loss is part of the selection process. Decide the rule first. After the final evaluation, record any new idea as a hypothesis to check with fresh data.

> **A minimum set of checks.** Test one tie, one very wrong forecast, a nonsquare matrix product, a common score shift, a duplicate batch and a changed class order with labels remapped to match. These tests catch different mistakes.

<!-- page -->

## 9. Ten exercises

Use natural logarithms. A support ticket here is one message requesting help. The class order is Billing (0), Access (1), Delivery (2). Route each ticket to the highest-probability team. The [full solutions](#solutions-to-the-ten-exercises) follow the mini project.

### Easy · Read a forecast

**1. The reviewer disagrees.** A ticket has logits $[\ln5,\ln2,\ln3]$. The reviewer selects Access. Find the probabilities, predicted team, observed class index $c$ and one-hot target. Compute the loss and its logit gradient.

**2. One team gains evidence.** Add $\ln3$ to Delivery's logit in Exercise 1. Recompute the probabilities, winning team and loss. Why does the ratio of Billing's probability to Access's stay fixed while both probabilities fall?

**3. One forecast changes.** Find the decisions, accuracy and mean cross-entropy below. Change only the third row to $[0.30,0.40,0.30]$. Which decisions change? Derive the exact change in mean loss using just the two versions of that row.

| Ticket | Billing | Access | Delivery | Observed team |
|:--|--:|--:|--:|:--|
| 1 | 0.60 | 0.10 | 0.30 | Billing |
| 2 | 0.20 | 0.25 | 0.55 | Delivery |
| 3 | 0.40 | 0.50 | 0.10 | Delivery |

### Medium · Debug and derive

**4. A test that passes by accident.** Two tickets have exponentiated logits $[1,2,1]$ and $[2,4,2]$. Compute the probabilities by normalizing each row. A programmer instead divides each entry by its column sum. Show the resulting table. Why does checking only the first row sum miss this error? What happens to that row under the faulty rule if we remove the second ticket?

**5. A class that appears impossible.** Shift the scores $[1003,1000,-997]$ to compute the log of the original sum of exponentials safely. Compute the losses for observed labels Delivery and Billing. Why can Delivery's probability round to zero while its log loss stays finite? Check the loss difference directly from the logits.

<!-- page -->

### Medium continued · Connect the training rules

**6. Two scores or one?** Classes 0 and 1 have logits $a,b$. Put $d=b-a$. Prove that $p_1=\sigma(d)$, the sigmoid from Chapter 7, and that categorical cross-entropy reduces to binary cross-entropy. For $a=\ln2$, $b=\ln8$ and observed class 1, find the loss and both logit derivatives. Compare one descent step on both independent scores with one on $d$ alone. Which learning rates give the same new difference?

**7. One matrix update.** Use $Z=XW$ without bias for three teams. The input rows are $[1,2]$ and $[2,-1]$, with labels 0 and 2 respectively. Start at zero weights. State the shapes of $X,W,Z$. Compute the mean loss gradient for $W$. Take one simultaneous step of size $6/5$. Find the new logits, mean loss and decisions.

### Hard · Investigate what the model can learn

**8. Six independent reviews.** Three reviewers pick Billing, two Access and one Delivery for one ticket. Let $q$ contain the vote fractions. The model predicts $p=[1/2,1/4,1/4]$. Show that averaging six one-hot losses gives cross-entropy with target $q$. Compute the loss and logit gradient. Which update reverses direction if we keep only the most popular label? Prove that $p=q$ uniquely minimizes this soft-target loss. First minimize $t-1-\ln t$ over $t>0$.

**9. Recover the logits.** Given $K$ positive probabilities summing to one, find all corresponding logits. Derive the unique choice satisfying $\sum_k z_k=0$. Apply it to $[1/7,2/7,4/7]$. Can finite logits reproduce $[1/3,2/3,0]$? Exhibit scores approaching this distribution.

**10. Which directions leave loss unchanged?** For one ticket of class $c$, set $z_k(t)=z_k+t h_k$ for fixed direction $h$ and real $t$. Denote probabilities by $p_k(t)$ and loss by $F(t)$. Derive $F'(t)$ and express $F''(t)$ as a sum of nonnegative terms. When does it vanish? What changes if scores must sum to zero? For $Z=XW$, find a weight change preserving every probability for every input.

<!-- page -->

## 10. One-page summary and mini project

### The chapter on one page

**Question.** Exactly one of $K$ classes is correct. For overlapping tags, model each tag’s yes or no outcome separately. For a single class, let $c$ be its index and $y$ its one-hot vector. A soft target $q$ is a distribution over the classes.

**Scores to probabilities.** The scores $z_k$ are logits. Exponentiate, then divide by the total across classes for this message. Only differences matter.

$$
p_k=\frac{e^{z_k}}{\sum_j e^{z_j}},\qquad
\ln\frac{p_k}{p_j}=z_k-z_j,\qquad
p_1=\sigma(z_1-z_0)\ \text{when }K=2.
$$

**Score the answer.** The hard-label loss reads the probability at the observed index. Put $m=\max_j z_j$, $s_j=z_j-m$ and $D=\sum_j e^{s_j}$. Compute log probabilities directly.

$$
\ln p_k=s_k-\ln D,\qquad
\ell=-\ln p_c=\ln D-s_c,\qquad H(q,p)=-\sum_j q_j\ln p_j.
$$

A uniform forecast costs $\ln K$ nats. For freely chosen probabilities the expected loss is smallest at the target distribution. Finite logits can only approach a target with an exact zero.

**Differentiate.** The symbol $\delta_{jk}$ equals one if $j=k$ and zero otherwise. Every score influences every share.

$$
\frac{\partial p_j}{\partial z_k}=p_j(\delta_{jk}-p_k),\qquad
\frac{\partial\ell}{\partial z_k}=p_k-y_k,\qquad
\frac{\partial H}{\partial z_k}=p_k-q_k.
$$

**Train.** With features $X$, weights $W$, logits $Z=XW$, probability rows $P$, one-hot rows $Y$ and mean loss over $n$ messages, update all weights at learning rate $\eta$.

$$
G=X^\top(P-Y)/n,\qquad W_{\rm new}=W-\eta G.
$$

**Check.** Each probability row sums to one. Each score gradient sums to zero across classes. A common shift leaves the probabilities unchanged. Pass logits to `F.cross_entropy`. A correct integer target has one index per message.

> **Inbox answer.** For the duplicate charge, $[\ln2,0,\ln3]$ gives $[1/3,1/6,1/2]$. Billing is correct, so the loss is $\ln3$. The score gradient is $[-2/3,1/6,1/2]$. The router initially chooses Delivery, but every score receives a correction.

<!-- page -->

### Mini project · How confident should the inbox be?

You are preparing a probability display for the support desk. The queue still sends each message to the most likely team. The desk also wants a realistic idea of how often that choice will be right. Your task is to adjust confidence without retraining the classifier or changing the destinations.

Use the fitted $W$ from Section 7. All messages in the project are synthetic and distinct. A repeated cue means the same coarse feature was observed on several messages. The **training set** of 36 messages was used to learn $W$. The **validation set** of 24 new messages will choose one setting. The **test set** of 30 further messages will evaluate the frozen choice. Keep the test table covered until you have made your choice.

### Change the gaps using temperature

A **temperature** $T$ is a positive number that divides every score before softmax. Applying this single adjustment to an already trained classifier is called **temperature scaling**. Write $p_k(T)$ for the new probabilities.

$$
p_k(T)=\frac{e^{z_k/T}}{\sum_j e^{z_j/T}},\qquad
\frac{p_k(T)}{p_j(T)}=e^{(z_k-z_j)/T}.
$$

For $T>0$, the sign of $z_k-z_j$ is the sign of $(z_k-z_j)/T$. Therefore rankings and ties stay the same. A temperature above one narrows gaps. A temperature below one widens them. The unadjusted model uses $T=1$.

**Plan before seeing the labels.**

1. Compare $T=0.5,1,2$. Choose the lowest validation mean cross-entropy. Resolve any exact tie by taking the smaller $T$.
2. Freeze that choice. Compare it with $T=1$ on the test set. Report both losses, both accuracies and the shares assigned to the winning teams.
3. Break the results down by cue. Write a short note to the support desk explaining what improved, what stayed fixed and what still needs evidence.

A forecast is **calibrated for its top choice** if among predictions with a given confidence, the fraction correct matches that confidence in the population. An observed fraction in a small sample can only estimate this property. Cross-entropy also considers how the remaining probability is distributed among the other classes.

<!-- page -->

### Mini project · Predict the effect by hand

On invoices we can shift the fitted scores to $[\ln4,0,0]$. Dividing all logits by $T$ scales this common shift, which softmax still cancels. The largest exponential is $e^{(\ln4)/T}=4^{1/T}$. Call this number $a_T$. The other two exponentials are $e^0=1$. Define $u_T$ as the leading probability and $v_T$ as the probability of **each** rival.

$$
u_T=\frac{a_T}{a_T+2},\qquad v_T=\frac1{a_T+2}.
$$

The three cue rows differ only in which team gets the leading share. For $T=0.5$, $1/T=2$ so $a_T=4^2=16$. For $T=1$, $a_T=4$. For $T=2$, $1/T=1/2$ so $a_T=\sqrt4=2$.

![For an invoice, the Billing share falls from eight ninths to two thirds to one half as the temperature rises from 0.5 to 1 to 2. The largest share stays with Billing.](figures/ch08-temperature.svg)

For a set of $N$ messages let $h$ count the correct leading choices. They receive probability $u_T$ and the other $N-h$ labels receive $v_T$. Thus the mean loss is

$$
L(T)=-\frac hN\ln u_T-\frac{N-h}{N}\ln v_T.
$$

This shortcut uses the special symmetry of the example. In another router the two losing classes can have different probabilities. Then the number of correct decisions alone would not determine the loss.

<!-- page -->

### Mini project · Choose the setting on validation mail

Read the counts below. The predictions for invoice, password and parcel are Billing, Access and Delivery respectively. Check the diagonal of the table. There are $5+4+3=12$ correct out of $8+8+8=24$. This gives $h/N=1/2$.

| Cue | Billing | Access | Delivery | Correct |
|:--|--:|--:|--:|--:|
| invoice | 5 | 1 | 2 | 5 |
| password | 2 | 4 | 2 | 4 |
| parcel | 2 | 3 | 3 | 3 |

For each setting, $L(T)=-(\ln u_T+\ln v_T)/2=-\ln(u_Tv_T)/2$. At $T=0.5$ the product is $(16/18)(1/18)=4/81$. At $T=1$ it is $(4/6)(1/6)=1/9$. At $T=2$ it is $(2/4)(1/4)=1/8$. The last product is largest, so the last loss is smallest.

```python
def evaluate(X, c, W, T):
    if not np.isfinite(T) or T <= 0:
        raise ValueError("Temperature must be positive and finite")
    p, losses, _ = row_results((X @ W) / T, c)
    chosen = p.argmax(axis=1)
    return losses, chosen, p.max(axis=1)

xv, cv = inbox([[5, 1, 2], [2, 4, 2], [2, 3, 3]])
temps = (0.5, 1., 2.)
validation = []
for T in temps:
    losses, chosen, top = evaluate(xv, cv, W, T)
    validation.append(losses.mean())
    print(f"{T:.1f}  {losses.mean():.6f}  "
          f"{(chosen == cv).mean():.3f}  {top.mean():.6f}")
selected = temps[np.argmin(validation)]
assert selected == 2.
```

Columns give temperature, mean loss, accuracy and mean confidence.

Expected output

```text
0.5  1.504077  0.500  0.888889
1.0  1.098612  0.500  0.666667
2.0  1.039721  0.500  0.500000
```

`np.argmin` gives the first position with the smallest value. The candidates are in ascending order, so this also implements our tie rule. Freeze $T=2$ now.

<!-- page -->

### Mini project · Open the test table

The previously chosen setting and the unadjusted model will each be scored on these same 30 messages. Do the calculation on paper before running the block.

| Cue | Billing | Access | Delivery | Correct |
|:--|--:|--:|--:|--:|
| invoice | 7 | 2 | 1 | 7 |
| password | 2 | 5 | 3 | 5 |
| parcel | 1 | 5 | 4 | 4 |

The diagonal sums to $7+5+4=16$ correct. The remaining $30-16=14$ are wrong. At $T=1$, a correct choice receives $2/3$ and a missed label gets $1/6$. At $T=2$, these become $1/2$ and $1/4$. Substitute into the mean loss.

$$
\begin{aligned}
L(1)&=\frac{16\ln(3/2)+14\ln6}{30}
\approx\frac{6.487442+25.084633}{30}\approx1.052402,\\
L(2)&=\frac{16\ln2+14\ln4}{30}
=\frac{(16+28)\ln2}{30}\approx1.016616.
\end{aligned}
$$

```python
xt, ct_test = inbox([[7, 2, 1], [2, 5, 3], [1, 5, 4]])
old, route_old, conf_old = evaluate(xt, ct_test, W, 1.)
new, route_new, conf_new = evaluate(xt, ct_test, W, selected)
np.testing.assert_array_equal(route_old, route_new)
hit = route_new == ct_test
assert hit.sum() == 16
np.testing.assert_allclose(new.mean(), 44*np.log(2)/30)
for scores, routes, conf in [(old, route_old, conf_old),
                             (new, route_new, conf_new)]:
    print(f"{scores.mean():.6f}  "
          f"{(routes == ct_test).mean():.6f}  "
          f"{conf.mean():.6f}")
```

Each row shows mean loss, accuracy and mean confidence, starting with the original model.

Expected output

```text
1.052402  0.533333  0.666667
1.016616  0.533333  0.500000
```

The mean loss fell by about $1.052402-1.016616=0.035786$ nats per message. The exact comparison of the two decision arrays rules out a swap of errors that happened to leave the total unchanged.

<!-- page -->

### Mini project · Check who benefited

A single average can hide a reversal. Select messages with a particular cue using its feature column. A **Boolean mask** is a list of true or false values that keeps just the entries marked true. The block displays the cue, number correct, original loss and adjusted loss.

```python
for j, name in enumerate(["invoice", "password", "parcel"]):
    mask = xt[:, j] == 1
    print(f"{name:8s} {hit[mask].sum()}  "
          f"{old[mask].mean():.6f}  {new[mask].mean():.6f}")
```

Expected output

```text
invoice  7  0.821353  0.901091
password 5  1.098612  1.039721
parcel   4  1.237242  1.109035
```

**Explain the reversal.** An invoice was correct seven times in ten. Reducing the leading share from $2/3$ to $1/2$ made those seven outcomes more expensive. The three misses became cheaper. Working out the difference for this cue alone gives

$$
\begin{aligned}
L_{\text{invoice}}(2)-L_{\text{invoice}}(1)
&=\frac7{10}\left[\ln2-\ln(3/2)\right]
+\frac3{10}[\ln4-\ln6]\\
&=\frac7{10}\ln(4/3)+\frac3{10}\ln(2/3)\\
&\approx0.079738.
\end{aligned}
$$

That positive difference is a deterioration. On parcels there were six misses, so the saving on those mistakes outweighed the higher penalty on the four correct labels. In this sample the largest improvement came on parcels.

### A note to the support desk

> Both versions sent the same 16 of 30 test messages to the right team. The adjusted display showed 50 percent confidence instead of about 67 percent, closer to the observed 53 percent success rate. The adjusted probabilities scored better on average but worse on invoices. Because success ranged from 4 to 7 in ten across the three groups, I’d collect more examples of each kind before relying on a single confidence estimate for every queue.

**Your deliverable.** Save the validation table, the two test rows, the three cue comparisons and your own four-sentence recommendation. If you want to try separate settings for the three cues, decide on a new selection procedure and reserve fresh evaluation data. This test table has already informed the idea.

<!-- page -->

## Solutions to the ten exercises

### 1. The reviewer disagrees

Exponentiation undoes the logarithm. The three positive weights are $e^{\ln5}=5$, $e^{\ln2}=2$ and $e^{\ln3}=3$. Their sum is $5+2+3=10$. Dividing each weight by this sum gives

$$
p=[5/10,2/10,3/10]=[0.5,0.2,0.3].
$$

The largest entry is at index 0, so the model chooses Billing. The reviewer chose Access at index $c=1$. The one-hot vector puts a 1 at that index and zeros elsewhere, giving $y=[0,1,0]$.

$$
\begin{aligned}
\ell&=-[0\ln0.5+1\ln0.2+0\ln0.3]\\
&=-\ln(1/5)=\ln5\approx1.609438.
\end{aligned}
$$

The derivative for score $k$ is $p_k-y_k$. In team order the gradient is

$$
p-y=[0.5-0,0.2-1,0.3-0]=[0.5,-0.8,0.3].
$$

Its entries sum to $0.5-0.8+0.3=0$. A descent step on the scores would lower Billing and Delivery and raise Access.

### 2. One team gains evidence

Delivery's score becomes $\ln3+\ln3=\ln9$, so its exponential goes from 3 to 9. The new sum is $5+2+9=16$. Therefore

$$
p_{\rm new}=[5/16,2/16,9/16]=[0.3125,0.125,0.5625].
$$

Delivery now wins. Access is still the true label, so its new loss is $-\ln(2/16)=-\ln(1/8)=\ln8\approx2.079442$. The increase is $\ln8-\ln5=\ln(8/5)\approx0.470004$.

The two unchanged exponential weights have the same ratio as before.

$$
\frac{5/10}{2/10}=\frac52,\qquad
\frac{5/16}{2/16}=\frac52.
$$

Both probabilities shrink by the common factor $10/16$. That factor cancels in their ratio. Even a team whose own score was untouched can lose probability when another team gains evidence.

<!-- page -->

### 3. One forecast changes

The largest entries in the three rows are 0.60, 0.55 and 0.50. They give the decisions Billing, Delivery and Access. The first two are correct, so accuracy is $2/3$. Read the probabilities at the observed labels to score the forecasts. They are $0.60,0.55,0.10$.

$$
\begin{aligned}
L&=\frac{-\ln0.60-\ln0.55-\ln0.10}{3}\\
&=-\frac13\ln(0.60\times0.55\times0.10)\\
&=-\frac13\ln(0.033)\approx1.137083.
\end{aligned}
$$

In the revised third row, Access still wins with 0.40. All decisions stay the same. The probability on the true team, Delivery, triples from 0.10 to 0.30. When we subtract the two means the first two losses cancel.

$$
\begin{aligned}
L_{\rm new}-L&=\frac{-\ln0.30+\ln0.10}{3}\\
&=\frac13\ln(0.10/0.30)=-\frac{\ln3}{3}\approx-0.366204.
\end{aligned}
$$

Thus the new mean is $-[\ln(0.033)+\ln3]/3=-\ln(0.099)/3\approx0.770878$ nats per ticket. Keeping the logarithms unrounded avoids a last-digit mismatch.

### 4. A test that passes by accident

The row sums are $1+2+1=4$ and $2+4+2=8$. Correct normalization gives

$$
\begin{bmatrix}
1/4&2/4&1/4\\
2/8&4/8&2/8
\end{bmatrix}
=\begin{bmatrix}
1/4&1/2&1/4\\
1/4&1/2&1/4
\end{bmatrix}.
$$

Doubling all three weights in a row leaves their shares unchanged. The faulty calculation uses column sums $1+2=3$, $2+4=6$ and $1+2=3$.

$$
\begin{bmatrix}
1/3&2/6&1/3\\
2/3&4/6&2/3
\end{bmatrix}
=\begin{bmatrix}
1/3&1/3&1/3\\
2/3&2/3&2/3
\end{bmatrix}.
$$

The first row sums to one by coincidence. The second sums to two. With the first ticket alone, the faulty rule gives $[1/1,2/2,1/1]=[1,1,1]$. Check **every** row sum and verify that a ticket's probabilities stay the same when unrelated tickets are added or removed.

<!-- page -->

### 5. A class that appears impossible

Call the log of the sum of the exponentials $S$. The maximum score is $m=1003$. Subtract it from each logit. The differences are

$$
1003-1003=0,\quad 1000-1003=-3,\quad -997-1003=-2000.
$$

Factoring $e^m$ out of the sum and using the logarithm of a product gives

$$
\begin{aligned}
S&=\ln(e^{1003}+e^{1000}+e^{-997})\\
&=\ln\!\left[e^{1003}(1+e^{-3}+e^{-2000})\right]\\
&=1003+\ln(1+e^{-3}+e^{-2000}).
\end{aligned}
$$

Let $r=\ln(1+e^{-3}+e^{-2000})$. Since $e^{-3}\approx0.0497871$ and $e^{-2000}$ is tiny, $r\approx\ln(1.0497871)\approx0.048587$. Thus $S\approx1003.048587$.

For the observed class $c$, its probability is $e^{z_c}/e^S$. Taking the negative logarithm gives $\ell=S-z_c$. Keep the small remainder $r$ separate by computing $(m-z_c)+r$.

$$
\begin{aligned}
\ell_{\rm Delivery}
&=[1003-(-997)]+r=2000+r\\
&\approx2000.048587,\\
\ell_{\rm Billing}
&=(1003-1003)+r=r\approx0.048587.
\end{aligned}
$$

In 64-bit floating-point arithmetic, $e^{-2000}$ rounds to zero. This hardly affects the denominator $1+e^{-3}+e^{-2000}$. But if we first compute the Delivery probability, its numerator becomes zero. Taking its logarithm would lose the information carried by the original score $-997$. Keeping the score until the subtraction preserves that information.

**A check using no exponentials.** For the same forecast the shared term $S$ cancels when we compare the losses of two possible labels.

$$
\begin{aligned}
\ell_{\rm Delivery}-\ell_{\rm Billing}
&=(S-z_2)-(S-z_0)\\
&=z_0-z_2=1003-(-997)=2000.
\end{aligned}
$$

The two numerical losses differ by exactly 2,000 nats at the displayed precision.

<!-- page -->

### 6. Two scores or one?

The two logits are $a$ and $b$. Divide the numerator and denominator of the class 1 probability by $e^b$. Recall that $\sigma(d)=1/(1+e^{-d})$.

$$
p_1=\frac{e^b}{e^a+e^b}
=\frac{1}{e^{a-b}+1}=\frac{1}{1+e^{-d}}=\sigma(d).
$$

The other probability is $p_0=1-p_1$. Write $y_1$ for the one-hot entry at class 1. Then $y_0=1-y_1$. Substitute into the categorical loss.

$$
\begin{aligned}
\ell&=-y_0\ln p_0-y_1\ln p_1\\
&=-(1-y_1)\ln[1-\sigma(d)]-y_1\ln\sigma(d).
\end{aligned}
$$

This is binary cross-entropy with label $y_1$ and probability $\sigma(d)$. In the example, $d=\ln8-\ln2=\ln4$. Thus $p_1=8/(2+8)=0.8$ and $p_0=0.2$. With class 1 observed, the loss is $-\ln0.8\approx0.223144$. The two derivatives are

$$
\frac{\partial\ell}{\partial a}=p_0-y_0=0.2-0=0.2,\qquad
\frac{\partial\ell}{\partial b}=p_1-y_1=0.8-1=-0.2.
$$

A simultaneous descent step with rate $\eta$ moves $a$ to $a-0.2\eta$ and $b$ to $b+0.2\eta$. Subtract to get the new difference.

$$
d_{\rm pair}=(b+0.2\eta)-(a-0.2\eta)=d+0.4\eta.
$$

For the single score $d$, the binary derivative is $\sigma(d)-y_1=-0.2$. Give that score its own learning rate $\lambda$. The update becomes $d_{\rm single}=d+0.2\lambda$. Equating the two new differences gives $0.2\lambda=0.4\eta$, hence $\lambda=2\eta$.

**Why the factor of two persists.** Set $g=p_1-y_1$. The class 0 derivative is $(1-p_1)-(1-y_1)=-g$. The paired update therefore changes the difference to $(b-\eta g)-(a+\eta g)=d-2\eta g$. Updating $d$ alone gives $d-\lambda g$. Choosing $\lambda=2\eta$ matches these plain gradient steps for either label. If we hold $a$ fixed and move only $b$, a single rate $\eta$ already suffices.

<!-- page -->

### 7. One matrix update

There is one row per ticket in $X$ and $Z$. Each ticket has two features and three scores. Thus $X$ has shape $2\times2$, $W$ has shape $2\times3$ and $Z=XW$ has shape $2\times3$. The features and one-hot targets are

$$
X=\begin{bmatrix}1&2\\2&-1\end{bmatrix},\qquad
Y=\begin{bmatrix}1&0&0\\0&0&1\end{bmatrix}.
$$

Starting at zero weights gives zero logits. Each exponential is one, so every entry of the probability matrix $P$ is $1/3$. The starting mean loss is $-\ln(1/3)=\ln3$. Subtract the targets to obtain

$$
P-Y=\frac13\begin{bmatrix}-2&1&1\\1&1&-2\end{bmatrix}.
$$

The derivative of logit $Z_{ik}$ with respect to feature weight $W_{jk}$ is $X_{ij}$. Multiply each score derivative by the corresponding input, sum over tickets and divide by two for the mean. Thus the weight gradient $G$ is

$$
\begin{aligned}
G&=\frac{X^{\mathsf T}(P-Y)}2
=\frac16\begin{bmatrix}1&2\\2&-1\end{bmatrix}
\begin{bmatrix}-2&1&1\\1&1&-2\end{bmatrix}\\
&=\frac16\begin{bmatrix}-2+2&1+2&1-4\\-4-1&2-1&2+2\end{bmatrix}
=\frac16\begin{bmatrix}0&3&-3\\-5&1&4\end{bmatrix}.
\end{aligned}
$$

Multiply by the negative rate $-6/5$ and add to zero. Then recompute both rows of logits.

$$
\begin{aligned}
W_{\rm new}&=\frac15\begin{bmatrix}0&-3&3\\5&-1&-4\end{bmatrix},\\
XW_{\rm new}&=\frac15\begin{bmatrix}0+10&-3-2&3-8\\0-5&-6+1&6+4\end{bmatrix}
=\begin{bmatrix}2&-1&-1\\-1&-1&2\end{bmatrix}.
\end{aligned}
$$

Billing wins on ticket 1 and Delivery on ticket 2. Both are correct. In each row subtracting the highest score leaves 0 at the observed class and $-3$ at both others. Its probability is $1/(1+2e^{-3})$. The two losses coincide, so the new mean is $\ln(1+2e^{-3})\approx0.094923$.

<!-- page -->

### 8. Six independent reviews

The vote fractions are $q=[3/6,2/6,1/6]=[1/2,1/3,1/6]$. Every reviewer sees the same probabilities. Grouping the six individual losses by the chosen class gives

$$
\begin{aligned}
L&=\frac{-3\ln p_0-2\ln p_1-\ln p_2}{6}\\
&=-\frac12\ln p_0-\frac13\ln p_1-\frac16\ln p_2
=-\sum_{k=0}^{2}q_k\ln p_k.
\end{aligned}
$$

This is the loss with a soft target. For $p=[1/2,1/4,1/4]$ it equals

$$
\frac12\ln2+\left(\frac13+\frac16\right)\ln4
=\frac12\ln2+\frac12(2\ln2)=\frac32\ln2\approx1.039721.
$$

The derivative for class $k$ on one review is $p_k-y_k$. Averaging leaves $p_k$ unchanged and replaces $y_k$ by its mean $q_k$. Hence the gradient is

$$
p-q=[1/2-1/2,1/4-1/3,1/4-1/6]=[0,-1/12,1/12].
$$

Keeping only the most popular label gives $p-[1,0,0]=[-1/2,1/4,1/4]$. A descent step on the logits raises the Access score with all votes and lowers it with the single label. Billing goes from no change to an increase. Delivery falls in both cases.

**Why matching the vote fractions is optimal.** For $t>0$ let $f(t)=t-1-\ln t$. Its derivative is $1-1/t=(t-1)/t$. This is negative below 1 and positive above 1. The minimum is $f(1)=1-1-\ln1=0$. Hence $-\ln t\geq1-t$, with equality only at $t=1$.

Write $H(q,p)$ for the soft-target loss. All vote fractions here are positive. Substitute $t=p_k/q_k$ into the inequality for each class.

$$
\begin{aligned}
H(q,p)-H(q,q)
&=\sum_k q_k(\ln q_k-\ln p_k)
=\sum_k q_k[-\ln(p_k/q_k)]\\
&\geq\sum_k q_k(1-p_k/q_k)
=\sum_k q_k-\sum_k p_k=1-1=0.
\end{aligned}
$$

Equality requires every ratio $p_k/q_k$ to be one. Therefore $p=q$ is the unique minimizing probability vector.

<!-- page -->

### 9. Recover the logits

Let $p_k>0$ be the requested probability of class $k$, with $\sum_k p_k=1$. Write $S=\sum_j e^{z_j}$ for the shared sum of exponentials. Every solution of the softmax equations must satisfy

$$
p_k=\frac{e^{z_k}}{S},\qquad
e^{z_k}=p_k S,\qquad
z_k=\ln p_k+\ln S.
$$

The number $\ln S$ is the same for every class. Conversely, choose any real $a$ and set $z_k=\ln p_k+a$. Then

$$
\frac{e^{z_k}}{\sum_j e^{z_j}}
=\frac{p_k e^a}{\sum_j p_j e^a}
=\frac{p_k e^a}{e^a(1)}=p_k.
$$

This proves that the entire family consists of $\ln p_k$ plus a shared constant. To impose the zero-sum condition, add up all $K$ logits and solve for $a$.

$$
\begin{aligned}
0&=\sum_k z_k=\sum_k\ln p_k+Ka,\\
Ka&=-\sum_k\ln p_k,\qquad
a=-\frac1K\sum_k\ln p_k.
\end{aligned}
$$

The constant is unique. Subtract the mean of the log probabilities from each log probability. For the given triple, the log probabilities are $-\ln7$, $\ln2-\ln7$ and $2\ln2-\ln7$. Their mean is

$$
\frac{3\ln2-3\ln7}{3}=\ln2-\ln7.
$$

Removing that mean gives $[-\ln2,0,\ln2]$. The exponentials $[1/2,1,2]$ sum to $7/2$, so their shares are indeed $[1/7,2/7,4/7]$.

**An exact zero.** Every exponential of a finite real logit is positive. Dividing by a positive finite sum cannot produce an exact zero. To approach $[1/3,2/3,0]$, take scores $[0,\ln2,-t]$ and increase $t$ toward infinity. The probabilities are

$$
\left[\frac1{3+e^{-t}},\frac2{3+e^{-t}},\frac{e^{-t}}{3+e^{-t}}\right].
$$

As $e^{-t}$ tends to zero, the three entries approach $1/3$, $2/3$ and 0 respectively. If a zero sum of scores is desired at each step, subtract the common mean $(\ln2-t)/3$ from all three entries of the score vector.

<!-- page -->

### 10. Which directions leave loss unchanged?

For a fixed observed class $c$, the loss at position $t$ is $F(t)=-\ln p_c(t)$. Each score changes at a constant rate $dz_k(t)/dt=h_k$. Using the one-hot label $y_k$ and the chain rule across all $K$ scores gives

$$
\begin{aligned}
F'(t)&=\sum_k\frac{\partial F}{\partial z_k}\frac{dz_k}{dt}
=\sum_k[p_k(t)-y_k]h_k\\
&=\sum_k p_k(t)h_k-\sum_k y_kh_k
=\sum_k p_k(t)h_k-h_c.
\end{aligned}
$$

Define $\mu(t)=\sum_k p_k(t)h_k$, the probability-weighted mean of the changes. Then $F'(t)=\mu(t)-h_c$. To differentiate again we need to know how each probability moves.

Let $S(t)=\sum_k e^{z_k(t)}$. Differentiate each exponential and divide by $S(t)$.

$$
\begin{aligned}
S'(t)&=\sum_k e^{z_k(t)}h_k,\\
\frac{S'(t)}{S(t)}
&=\sum_k\frac{e^{z_k(t)}}{S(t)}h_k
=\sum_k p_k(t)h_k=\mu(t).
\end{aligned}
$$

For class $j$, take the logarithm of $p_j(t)=e^{z_j(t)}/S(t)$ and differentiate. The derivative of the log of a positive function is its derivative divided by its value.

$$
\begin{aligned}
\ln p_j(t)&=z_j(t)-\ln S(t),\\
\frac{p'_j(t)}{p_j(t)}&=h_j-\frac{S'(t)}{S(t)}=h_j-\mu(t),\\
p'_j(t)&=p_j(t)[h_j-\mu(t)].
\end{aligned}
$$

The term $h_c$ is constant. Substitute the probability derivatives into the derivative of $\mu(t)$.

$$
\begin{aligned}
F''(t)&=\sum_j p'_j(t)h_j\\
&=\sum_j p_j(t)h_j^2-\mu(t)\sum_j p_j(t)h_j\\
&=\sum_j p_j(t)h_j^2-\mu(t)^2.
\end{aligned}
$$

We have a difference of two nonnegative quantities. To see its sign, rewrite it as an average of squares.

<!-- page -->

### 10 continued · Find the directions of zero change

For brevity write $p_j$ and $\mu$ for their values at the current $t$. Expand the square of each deviation from the weighted mean. Use $\sum_j p_jh_j=\mu$ and $\sum_j p_j=1$.

$$
\begin{aligned}
\sum_j p_j(h_j-\mu)^2
&=\sum_j p_j(h_j^2-2\mu h_j+\mu^2)\\
&=\sum_j p_jh_j^2-2\mu\sum_j p_jh_j+\mu^2\sum_j p_j\\
&=\sum_j p_jh_j^2-2\mu^2+\mu^2\\
&=\sum_j p_jh_j^2-\mu^2=F''(t).
\end{aligned}
$$

Each probability is positive at finite logits and each square is nonnegative. The sum can vanish only if every square is zero. Consequently every $h_j$ must equal $\mu$. Conversely, when all components have a common value $a$, the weighted mean is $a\sum_jp_j=a$. Both $F''(t)$ and $F'(t)=a-a$ vanish. The scores all shift by $ta$, leaving the probabilities and loss unchanged.

**Fix the sum of scores.** If scores start at sum zero and must keep that sum for every $t$, then

$$
0=\sum_k(z_k+t h_k)=0+t\sum_k h_k.
$$

This requires $\sum_k h_k=0$. A common direction $h_k=a$ would require $Ka=0$, so $a=0$. Every nonzero allowed direction therefore has a strictly positive second derivative. This removes the ambiguity due to a shared shift. A single hard label can still favor ever larger score differences.

**Back to the weight matrix.** Choose any vector $r$ with one entry per input feature and add it to every column of $W$. For ticket $i$ and class $k$, the new score is

$$
Z'_{ik}=\sum_j X_{ij}(W_{jk}+r_j)
=\sum_j X_{ij}W_{jk}+\sum_j X_{ij}r_j
=Z_{ik}+\sum_j X_{ij}r_j.
$$

The added term depends on the ticket but is identical for all its classes. Every row of probabilities is preserved for every input. Two different weight matrices can therefore represent exactly the same classifier.

> **Bridge to Chapter 9.** Multiplying the probabilities of observed labels and adding their logarithms gave two ways to compare routers. Chapter 9 will hold the data fixed and vary the model parameters. This view will explain how the same principle can lead to cross-entropy for team labels and squared error for a numerical measurement.
