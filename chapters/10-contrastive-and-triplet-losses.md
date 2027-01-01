# Chapter 10 · Contrastive and Triplet Losses

*The Bridges to AI: From First Model to Modern Transformers*

**Stage 2 · Losses**

## 1. Why it matters in AI

A shopper sends a photo of a chipped mug. “Can I buy another one like this?” The support desk searches a catalog that changes every week. The right answer might be a design added yesterday. The original training data may never have contained a photo of it.

A **classifier** chooses among a set of named categories. An image **retrieval** system takes a picture, called a **query**, and returns similar pictures from a collection, called the **gallery**. The desk could add a new design by storing its catalog photo and comparing incoming photos with it.

Everything depends on the meaning of “similar.” For a replacement mug, the printed pattern matters. The color of the table underneath it probably does not. We need a way to teach the computer that distinction.

An **encoder** is a function that turns an input into a list of numbers. The resulting list, called an **embedding**, gives the input a position in a space where we can measure distances. In **metric learning** we train the encoder so that distance reflects a relationship we care about. A **loss** is a numerical cost that guides that training.

A pairwise **contrastive loss** can use a label saying whether two pictures match. A **triplet loss** asks the encoder to put one correct result closer to a query than an incorrect result by a specified amount. We will see why a model can satisfy every triplet while still retaining a distracting background feature.

### A real example from image learning

In [SimCLR, by Chen and colleagues](https://github.com/google-research/simclr), two randomly altered views of one source image supply a match. Alterations such as cropping and changing color are called **augmentations**. The system learns to pick the other view from a set of candidates. The authors’ [loss implementation](https://github.com/google-research/simclr/blob/master/objective.py) compares vector directions, excludes a view’s comparison with itself and scores the candidate choice with cross-entropy. We will build a small version of that last calculation as well as the two margin losses.

> **The desk’s puzzle.** A model makes no training mistakes and its triplet cost reaches zero. A second model still has a small pair cost. Which one should the desk use to find designs it has never seen?

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 From a photo to a point

A **feature** is a number measured from an input. To see every step without processing thousands of pixels, we will use two invented measurements per image. One describes a feature of the design, such as a measurement of its pattern. The other describes the background. A number such as 2.4 is a feature value, while a name such as “design C” is the answer supplied by the catalog.

A **vector** is an ordered list of numbers. Each entry is a **coordinate**. In two dimensions a vector $u=(u_1,u_2)$ locates a point on a plane. In $k$ dimensions it has coordinates $u_1,\ldots,u_k$. We will use row vectors, as in a table with one row per picture.

Subtract two vectors coordinate by coordinate. If $u=(4,1)$ and $v=(1,3)$, the displacement from $v$ to $u$ is

$$
r=u-v=(4-1,1-3)=(3,-2).
$$

The **dot product** of two same-length vectors multiplies corresponding coordinates and adds the products. The letter $j$ numbers coordinates and $\sum$ means add the listed terms.

$$
u\cdot v=\sum_{j=1}^k u_j v_j,\qquad
(4,1)\cdot(1,3)=4(1)+1(3)=7.
$$

The **Euclidean norm** is the length of a vector. It is the nonnegative square root of its dot product with itself. For the displacement above,

$$
\lVert r\rVert_2=\sqrt{r\cdot r}
=\sqrt{3^2+(-2)^2}=\sqrt{13}.
$$

In the plane this is the Pythagorean theorem. Walking three units horizontally and two vertically forms a right triangle. The straight-line length is the length of its diagonal.

Multiplying a vector by a scalar $c$ multiplies every coordinate by $c$. The length scales by the absolute value $|c|$, which means the magnitude of $c$ without its sign.

$$
\lVert cr\rVert_2
=\sqrt{\sum_j c^2r_j^2}
=\sqrt{c^2}\sqrt{\sum_j r_j^2}
=|c|\lVert r\rVert_2.
$$

<!-- page -->

### 2.2 Comparing directions

For any nonzero $u$, define its **unit vector** $\hat u=u/\lVert u\rVert_2$. Dividing by its length is called **normalization** here. The new vector has length one because

$$
\lVert\hat u\rVert_2=\frac1{\lVert u\rVert_2}\lVert u\rVert_2=1.
$$

The **cosine similarity** of two nonzero vectors is the dot product of their unit vectors. Write it as $s(u,v)$.

$$
s(u,v)=\hat u\cdot\hat v
=\frac{u\cdot v}{\lVert u\rVert_2\lVert v\rVert_2}.
$$

A similarity is larger for a closer match under this rule. A distance is smaller. The cosine describes direction. For example, $(3,4)$ has length 5 and $(6,8)$ has length 10. Both normalize to $(3/5,4/5)$. Their similarity is $9/25+16/25=1$ although their raw vectors have different lengths. The zero vector has no direction.

### 2.3 One matrix for all photos

A **matrix** is a rectangular table of numbers. Its shape gives the number of rows followed by the number of columns. Multiplying a row vector $x$ by a matrix $W$ takes its dot product with each column of $W$ to produce an output row $z$. Consider

$$
x=(2,3),\qquad W=\begin{bmatrix}2&0\\0&1/2\end{bmatrix}.
$$

Then $z=xW=(2(2)+3(0),2(0)+3(1/2))=(4,1.5)$. This map stretches the first coordinate and compresses the second. It is an example of a **linear encoder**, in which each output is a weighted sum of the inputs.

The entries of $W$ are **parameters**, numbers adjusted during learning. If $X$ holds all photos as rows, multiplying $XW$ applies the same encoder to all of them. This is **weight sharing**. When the weights change, many points can move together.

The **transpose** $X^\top$ exchanges rows and columns. If $X$ has shape $B\times d$, its transpose has shape $d\times B$. We will use this operation to collect learning signals for the same feature from several photos.

<!-- page -->

### 2.4 A loss that can switch off

For a real number $t$, define the **positive part**

$$
[t]_+=\max(0,t)=
\begin{cases}
0 & \text{when }t\le0,\\
t & \text{when }t>0.
\end{cases}
$$

This shape is also called a **hinge**. Picture a parking rule with two hours free. If $t$ equals time parked minus two hours, $[t]_+$ counts the chargeable time. Staying 90 minutes gives $[-0.5]_+=0$. Staying three hours gives $[1]_+=1$.

A **derivative** measures how fast an output changes near a chosen input. For a single input $t$ and function $f$, the slope is written $f'(t)$. The hinge has derivative 0 below zero and 1 above zero. At the corner those two slopes disagree, so there is no ordinary derivative. Our code will use the value zero there as an update convention.

For comparison, $[t]_+^2$ equals zero on the left and $t^2$ on the right. Its slopes are 0 and $2t$. At zero the difference quotient $([h]_+^2-0)/h$ is 0 for $h<0$ and $h$ for $h>0$. Both sides approach zero, so the squared hinge has a derivative at zero.

### 2.5 From a derivative to a move

A **partial derivative** changes one coordinate while holding all other inputs fixed. The **gradient** $\nabla_u L$ of a scalar loss $L$ with respect to a vector $u$ collects the partial derivatives in coordinate order. **Gradient descent** moves against the gradient using a positive step multiplier $\eta$, called the learning rate.

$$
u_{\rm new}=u-\eta\nabla_u L.
$$

Compute all derivatives at the old settings before updating any of them. If $u=(3,2)$, $\nabla_u L=(2,-1)$ and $\eta=0.1$, then $u_{\rm new}=(3-0.2,2+0.1)=(2.8,2.1)$.

The **chain rule** multiplies rates along a path. If $t$ changes $r$ and $r$ changes $L$, then $dL/dt=(dL/dr)(dr/dt)$. When several paths connect the same input to the loss we add their contributions. This will explain why a photo used in many comparisons gets one combined gradient.

<!-- page -->

### 2.6 The calculus and probability behind candidate choices

For any real $r$, the derivative of $r^2$ is $2r$. For $r>0$, the derivative of $\sqrt r=r^{1/2}$ is $\tfrac12 r^{-1/2}=1/(2\sqrt r)$. These follow from the power rule, $d(r^c)/dr=cr^{c-1}$ wherever the expressions apply. The second formula explains why zero distance deserves special attention.

A **probability distribution** over a finite list assigns each choice a nonnegative share of a total of one. If we sample uniformly, every choice is equally likely. An **expectation** is the average of possible values weighted by their probabilities. For instance, sampling a cost of 1 with probability $3/4$ and a cost of 5 with probability $1/4$ gives expected cost $(3/4)1+(1/4)5=2$.

The **exponential** $e^t$ is positive, with base $e\approx2.71828$. Its derivative is $e^t$. Its inverse is the **natural logarithm** $\ln r$ for $r>0$, whose derivative is $1/r$. We will use $\ln(e^t)=t$, $\ln(a/b)=\ln a-\ln b$ for $a,b>0$, and $e^{u-v}=e^u/e^v$.

Chapter 8’s **softmax** turns scores $z_1,\ldots,z_K$ into probabilities. The share for choice $j$ is

$$
q_j=\frac{e^{z_j}}{\sum_{l=1}^K e^{z_l}}.
$$

Dividing by the shared sum makes the shares add to one. If $c$ is the recorded correct position, the **categorical cross-entropy** for this one answer is $-\ln q_c$. For scores $(\ln2,0,0)$, the exponential weights are $(2,1,1)$. The first position receives probability $2/(2+1+1)=1/2$. If that position is correct the loss is $-\ln(1/2)=\ln2$.

Chapter 9 showed that this is a **negative log-likelihood**, the negative log probability assigned to an observed choice. We can apply it to a set of candidate photos. The two margin losses below can also be used directly, without first assigning any probabilities.

<!-- page -->

## 3. Intuition · A catalog on a movable board

Imagine pinning photos to a board. Your task is to arrange the photos so that, starting at the shopper’s picture, the nearest catalog photo is the right replacement. Each pin has coordinates. The encoder learns how to choose those coordinates from a photograph.

![The anchor shows a striped mug on a warm background. Its matching design has a different view and background. A dotted mug shares the first background and is a negative.](figures/ch10-photos.svg)

For this search, two photos **match** when the catalog design is the same. We call a match a **positive** and a different design a **negative**. The **anchor** is the picture from which a comparison is made. Here the shopper’s photo is the anchor. The other view of the striped mug is its positive. The dotted mug is its negative.

### A pair uses a ruler

Imagine joining two matching pins with an elastic band. A long band pulls the pins together strongly. Bringing them together relaxes it. For two different designs, imagine a spacer that pushes the pins apart only when the gap is too small. The minimum desired gap is a **margin**.

These are two distinct tests. A matching pair can still have a cost even when every unrelated mug is far away. A different pair can have zero cost even if it is the closest available alternative.

<!-- page -->

### A triplet uses a race

Stand at the anchor. How far must you walk to the positive? How far to the negative? A **triplet** contains all three photos. Its rule asks the positive to win by enough. We will compare the squares of those two walking distances.

Suppose the distances are 2 to the positive and 3 to the negative. The squared distances are 4 and 9. The positive wins by $9-4=5$ squared units. With a required lead of 1, the triplet is satisfied. The pair rule would still pull the two matching points together because their distance is 2.

### When the ruler pushes and when it pulls

The next figure uses a pair margin of 2. Follow one curve at a time. A match becomes more expensive as distance grows. A nonmatch costs less until the distance reaches 2, then incurs no penalty at all.

![The matching-pair loss increases from zero. The different-pair loss decreases to zero at distance 2 and stays there. Both cost 0.5 at distance 1.](figures/ch10-pair.svg)

The curves cross at a distance of 1. That is a fact about the two training penalties. It gives us no information about how often customers bring in mugs outside the catalog, or how costly a wrong replacement might be. Choosing when to accept a match is a separate decision.

> **A third game.** Put several catalog photos in a row and ask the shopper to pick one. Convert similarities to probabilities and charge the negative log probability of the correct pick. Now a strong competitor can affect the answer even if the positive is already first.

<!-- page -->

## 4. Formal definitions

### 4.1 Inputs, embeddings and distances

Let $x_i$ be the feature row for photo $i$, with $d$ real entries. Write $f_\theta$ for an encoder with parameters $\theta$. It produces the embedding $z_i=f_\theta(x_i)$ with $k$ real coordinates. The **embedding space** is where these output vectors live. The encoder’s input and output need not have the same dimension.

For two embedding vectors $u$ and $v$, let $u_j$ and $v_j$ denote their entries at coordinate $j$. Define

$$
\begin{aligned}
D(u,v)&=\lVert u-v\rVert_2
=\sqrt{\sum_{j=1}^k (u_j-v_j)^2},\\
S(u,v)&=D(u,v)^2=\sum_{j=1}^k (u_j-v_j)^2.
\end{aligned}
$$

$D$ is ordinary Euclidean distance. $S$ is squared Euclidean distance. Both rank a list of candidates in the same order because squaring preserves order for nonnegative numbers. If $0\le b<c$, then $c^2-b^2=(c-b)(c+b)>0$.

A **metric** is a distance that is nonnegative, symmetric, zero exactly for identical points, and satisfies the triangle inequality. This last condition says the direct distance cannot exceed the length of a detour through a third point. Euclidean distance has these properties. Its square can violate the triangle inequality. On a number line,

$$
S(0,2)=4,\qquad S(0,1)+S(1,2)=1+1=2.
$$

We can still use $S$ as a training cost. Also, distinct photos may receive identical embeddings. A zero distance between their embeddings does not prove the underlying photographs are identical.

### Our linear encoder

For a batch of $B$ photos, let $X$ be the $B\times d$ input matrix. Let $W$ be a $d\times k$ weight matrix. The batch of embeddings is $Z=XW$, with entries

$$
Z_{ij}=\sum_{l=1}^d X_{il}W_{lj}.
$$

Here $l$ numbers input features, $i$ selects a photo and $j$ selects an output coordinate. We train the same $W$ for every role in a comparison. Later chapters will replace this linear map with a network while keeping the loss calculations.

<!-- page -->

### 4.2 Pairwise contrastive loss

For a pair $(u,v)$ let $y=1$ mean the two photos match and $y=0$ mean they differ. Let $m>0$ be the requested minimum distance for a different pair. Abbreviate $D(u,v)$ by $D$. Our **pairwise contrastive loss** is

$$
\boxed{C(u,v,y)=\frac{y}{2}D^2+\frac{1-y}{2}[m-D]_+^2.}
$$

A **margin** is a requested amount of separation. The pair margin $m$ is expressed in distance units. The factor $1/2$ makes the derivative of a square simpler. Some implementations reverse the label convention or omit this factor. We will use this formula in every example.

| Relationship | Condition | Cost |
|:--|:--|:--|
| Match | All $D$ | $D^2/2$ |
| Different | $D<m$ | $(m-D)^2/2$ |
| Different | $D\ge m$ | 0 |

### 4.3 Triplet loss

Write $a$ for the anchor embedding, $p$ for a matching positive and $n$ for a nonmatching negative. Use different photos for the anchor and positive. Let $\alpha>0$ be the triplet margin in **squared distance units**. Define the signed violation $t$ and the loss $T$ by

$$
t=S(a,p)-S(a,n)+\alpha,\qquad
\boxed{T(a,p,n)=[t]_+.}
$$

We call a triplet **active** when $t>0$, meaning it pays a penalty. At $t=0$ the loss is zero. When $t<0$ there is additional separation beyond the required lead.

A different convention uses $[D(a,p)-D(a,n)+m]_+$. Both formulas reward a positive that is closer than the negative. The margin, numerical value and derivatives differ. We will use the squared version unless a comparison explicitly says otherwise.

### 4.4 What is averaged?

If a list contains $M$ comparisons with individual losses $L_1,\ldots,L_M$, its mean is $L=(1/M)\sum_{i=1}^M L_i$. Each comparison counts once. The same photo can occur several times. We will specify which pairs or triplets enter the list, since changing the list changes the learning problem.

<!-- page -->

### 4.5 Contrastive learning with several candidates

**Contrastive learning** is a family of methods that use the relationship between matches and alternatives. The pairwise margin formula is one member. Another common choice is a candidate classification loss often called **InfoNCE**. We use the following single-positive version.

Let $a$ be a query embedding and $v_1,\ldots,v_K$ the candidates, with $K\ge2$. Let $c$ index the only positive in this list. Give candidate $j$ a similarity $s_j$, such as the cosine between $a$ and $v_j$. The **temperature** $\tau>0$ divides the scores before softmax. Define

$$
q_j=\frac{e^{s_j/\tau}}{\sum_{l=1}^K e^{s_l/\tau}},
\qquad L_{\rm NCE}=-\ln q_c.
$$

All the $q_j$ refer to choices within this candidate list. Adding more candidates can change them even when no existing embedding moves. They do not give an unconditional probability that the catalog contains the design.

A common training scheme puts two altered views of each source into the same batch. Take one view as the anchor. The other view of its source is the positive. All views of other sources serve as negatives. With $B$ source images there are $2B$ views. Excluding the anchor leaves one positive and $2B-2$ negatives for that anchor. Each view can take a turn as the anchor.

### 4.6 How will we judge the result?

**Retrieval** ranks gallery items by increasing distance. The first result is the **nearest neighbor**. For a query known to have one correct gallery entry, **top-1 accuracy** is the fraction of such queries for which that entry comes first. Break ties by taking the first gallery position. Keep the ordering fixed.

**Verification** asks whether a proposed match should be accepted. We will accept a proposed pair if its distance is at most a threshold $h\ge0$. A **false acceptance** accepts an incorrect match. A **false rejection** rejects a correct match.

In the project we combine the tasks. We find the nearest item, then either return it or report “absent.” When the correct design is absent, only a rejection is correct. When it is present, the system must return the correct design. A wrong identity and a rejection can both count as errors on a present query, but they call for different fixes.

<!-- page -->

## 5. Derive the losses and the learning signals

### 5.1 Build the two pair penalties

Begin with a match. The desired distance is zero. The miss is $D-0=D$. Charge half its square, $D^2/2$. We use the square to apply a stronger correction to a pair that is farther apart.

For a different pair, any distance $D\ge m$ is acceptable. The **shortfall** is how far the distance lies below $m$. For $D<m$ this is $m-D$. Otherwise it is zero. Combining the cases gives $[m-D]_+$. Charge half the square of that shortfall.

Let $C_1=D^2/2$ and $C_0=[m-D]_+^2/2$. A binary label selects one rule.

$$
\begin{aligned}
C&=y C_1+(1-y)C_0,\\
C\big|_{y=1}&=1\cdot C_1+0\cdot C_0=C_1,\\
C\big|_{y=0}&=0\cdot C_1+1\cdot C_0=C_0.
\end{aligned}
$$

The choice of half a square is a modeling decision. Our rules specify which arrangements should have zero cost, but several possible penalties would have that property.

### Read the slopes directly on the ruler

For a matching pair $dC_1/dD=D$. For a different pair inside the margin set $b=m-D$. Then $db/dD=-1$ and

$$
\frac{dC_0}{dD}=\frac{d(b^2/2)}{db}\frac{db}{dD}
=b(-1)=D-m.
$$

Outside the margin $C_0$ is the constant zero, so $dC_0/dD=0$. At $D=m$ the inside slope $D-m$ tends to zero as well. That agrees with the squared hinge in Section 2.

For a nonzero gap, a positive slope tells gradient descent to reduce the distance. A negative slope tells it to increase the distance. But our encoder supplies **coordinates**. The next step is to find how a distance changes when one coordinate moves.

<!-- page -->

### 5.2 Differentiate a distance one coordinate at a time

Set $r=u-v$ and write $r_j=u_j-v_j$. The squared separation is $S=\sum_{l=1}^k r_l^2$. In a derivative with respect to $u_j$ only term $j$ can change. The roles of the endpoints have opposite signs.

$$
\begin{aligned}
\frac{\partial S}{\partial u_j}
&=2(u_j-v_j)\frac{\partial(u_j-v_j)}{\partial u_j}
=2r_j(1)=2r_j,\\
\frac{\partial S}{\partial v_j}
&=2(u_j-v_j)\frac{\partial(u_j-v_j)}{\partial v_j}
=2r_j(-1)=-2r_j.
\end{aligned}
$$

When $D>0$ we have $S>0$. Use $D=\sqrt S$ and the chain rule.

$$
\begin{aligned}
\frac{\partial D}{\partial u_j}
&=\frac1{2\sqrt S}\frac{\partial S}{\partial u_j}
=\frac{2r_j}{2D}=\frac{r_j}{D},\\
\frac{\partial D}{\partial v_j}
&=\frac1{2\sqrt S}\frac{\partial S}{\partial v_j}
=\frac{-2r_j}{2D}=-\frac{r_j}{D}.
\end{aligned}
$$

Collecting coordinates gives $\nabla_u D=r/D$ and $\nabla_v D=-r/D$. The vector $r/D$ has length one. It points from $v$ toward $u$.

**A direction check.** Take $r=(3,4)$. Then $D=\sqrt{9+16}=5$. The first coordinate derivative is $3/5$ and the second is $4/5$. The same small change in the second coordinate produces a larger first-order distance change. This is because more of the displacement lies along that axis.

**Why exclude zero?** If $u=v$, then $r/D$ would be $0/0$ in each coordinate. Move just one coordinate by a signed amount $h$. The new distance is $|h|$. The difference quotient is $|h|/h$, which equals 1 from the right and $-1$ from the left. The norm has no ordinary derivative at that point. The squared distance still has derivative zero there.

<!-- page -->

### 5.3 Find the pair gradients, including collisions

For matches we can avoid the square root entirely. Since $C_1=S/2$,

$$
\nabla_u C_1=\tfrac12(2r)=r,\qquad
\nabla_v C_1=\tfrac12(-2r)=-r.
$$

These formulas include $D=0$, where $r=0$. For a different pair with $0<D<m$, combine the slope from Section 5.1 and the direction from Section 5.2.

$$
\begin{aligned}
\nabla_u C_0&=\frac{dC_0}{dD}\nabla_u D
=(D-m)\frac{r}{D},\\
\nabla_v C_0&=(D-m)\left(-\frac rD\right)=-\nabla_u C_0.
\end{aligned}
$$

For $D\ge m$ both gradients are zero. In the active region $D-m<0$, so subtracting the first gradient moves $u$ along $r$ and away from $v$. Its magnitude is $(m-D)\lVert r/D\rVert_2=m-D$.

### A different pair at exactly the same point

The penalty at $D=0$ is $m^2/2$. To check differentiability, change just the first coordinate of $u$ by $h$ with $0<|h|<m$. Let $g(h)$ be the resulting cost. Then

$$
\begin{aligned}
g(h)&=\tfrac12(m-|h|)^2
=\tfrac12m^2-m|h|+\tfrac12h^2,\\
\frac{g(h)-g(0)}h&=-m\frac{|h|}h+\frac h2.
\end{aligned}
$$

As $h$ approaches zero from above, the slope approaches $-m$. From below, it approaches $m$. There is no single derivative. Every small displacement reduces the penalty, but no particular direction is preferred.

The code returns a zero update at this collision, matching the behavior of the PyTorch norm used below. This is a convention. It can leave the model stuck. Inspect whether distinct inputs have identical representations, whether all initial weights are zero, or whether the label contradicts the data. Adding a tiny number to a denominator by itself would still leave a zero displacement in the numerator.

<!-- page -->

### 5.4 Prove how two freely movable points respond

For this calculation adjust the embeddings themselves. Let $u',v'$ be the new points, let $r'=u'-v'$ and let $D'=\lVert r'\rVert_2$. Move both endpoints simultaneously at learning rate $\eta>0$.

**Match.** The gradients are $r$ and $-r$. Subtract them.

$$
\begin{aligned}
u'&=u-\eta r,\qquad v'=v+\eta r,\\
r'&=(u-\eta r)-(v+\eta r)\\
&=u-v-2\eta r=(1-2\eta)r,\\
D'&=|1-2\eta|D.
\end{aligned}
$$

For $0<\eta<1$ and $D>0$ the gap shrinks because $|1-2\eta|<1$. At $\eta=1/2$ both points land at their midpoint. At $\eta=1$ they exchange positions with no change in distance. A still larger step can make the gap grow.

**Different pair with $0<D<m$.** Put $e=r/D$, the unit direction. Now $r=De$ and the endpoint gradients are $-(m-D)e$ and $(m-D)e$.

$$
\begin{aligned}
u'&=u+\eta(m-D)e,\qquad v'=v-\eta(m-D)e,\\
r'&=r+2\eta(m-D)e=[D+2\eta(m-D)]e,\\
D'&=D+2\eta(m-D).
\end{aligned}
$$

The last scalar is positive. At $\eta=1/2$, the distance becomes exactly $m$. For larger steps the pair moves beyond the margin and the penalty is zero. In either case the two displacements cancel, so $(u'+v')/2=(u+v)/2$.

These are guarantees for one pair of free points. A shared encoder cannot generally move each pair independently. Even at a small learning rate, improving the mean over many terms can increase the cost of a particular pair.

<!-- page -->

### 5.5 Turn a ranking requirement into a triplet loss

We want the negative to have squared distance at least $\alpha$ greater than the positive. Rearrange this condition one operation at a time.

$$
\begin{aligned}
S(a,n)&\ge S(a,p)+\alpha,\\
0&\ge S(a,p)+\alpha-S(a,n),\\
S(a,p)-S(a,n)+\alpha&\le0.
\end{aligned}
$$

The final left side is the signed violation $t$. A positive value measures the missing lead. Taking the hinge makes all satisfactory arrangements cost zero. Thus $T=[S(a,p)-S(a,n)+\alpha]_+$.

For an active triplet expand both squares using $a,p,n$ as vectors.

$$
\begin{aligned}
S(a,p)&=(a-p)\cdot(a-p)
=a\cdot a-2a\cdot p+p\cdot p,\\
S(a,n)&=(a-n)\cdot(a-n)
=a\cdot a-2a\cdot n+n\cdot n,\\
t&=2a\cdot(n-p)+p\cdot p-n\cdot n+\alpha.
\end{aligned}
$$

The two copies of $a\cdot a$ cancel. With $p,n$ held fixed, the violation is linear in $a$ plus a constant. This cancellation will explain the anchor gradient.

### Why squared and ordinary margins disagree

Let $D_p=D(a,p)$ and $D_n=D(a,n)$. The required lead is

$$
D_n^2-D_p^2=(D_n-D_p)(D_n+D_p)\ge\alpha.
$$

If $D_n+D_p>0$, we can divide to obtain $D_n-D_p\ge\alpha/(D_n+D_p)$. The ordinary distance gap required by a fixed squared margin depends on both distances. If both distances vanish, the original inequality fails because $0<\alpha$.

With $\alpha=1$, a positive at distance 0 requires $D_n\ge1$. A positive at distance 2 requires $D_n\ge\sqrt5\approx2.236$, an ordinary lead of about 0.236. An unsquared margin of 1 would require $D_n\ge3$ in the second case. Always check what a library routine measures.

<!-- page -->

### 5.6 Differentiate the three roles

If $t>0$, the loss equals $t$. Differentiate each coordinate, using the squared-distance derivatives. The margin is fixed and contributes no derivative.

$$
\begin{aligned}
\frac{\partial T}{\partial a_j}
&=2(a_j-p_j)-2(a_j-n_j)\\
&=2a_j-2p_j-2a_j+2n_j=2(n_j-p_j),\\
\frac{\partial T}{\partial p_j}
&=-2(a_j-p_j)-0=2(p_j-a_j),\\
\frac{\partial T}{\partial n_j}
&=0-[-2(a_j-n_j)]=2(a_j-n_j).
\end{aligned}
$$

Therefore

$$
\nabla_a T=2(n-p),\qquad
\nabla_p T=2(p-a),\qquad
\nabla_n T=2(a-n).
$$

If $t<0$, all derivatives are zero because the loss is locally constant. At $t=0$ the hinge has a corner. We choose zero there. For $t>0$, the three gradients sum to

$$
2(n-p)+2(p-a)+2(a-n)=2(n-p+p-a+a-n)=0.
$$

Translating all three points by the same amount leaves both separations unchanged. The sum is a useful check on our signs.

### Interpret the actual moves

A simultaneous step on the three embeddings themselves gives

$$
\begin{aligned}
a'&=a+2\eta(p-n),\\
p'&=p+2\eta(a-p),\\
n'&=n+2\eta(n-a).
\end{aligned}
$$

The positive moves toward the old anchor for a sufficiently small step. The negative moves away from the old anchor if the two points are distinct. The anchor moves in the direction from the negative toward the positive. These movements happen together.

A lower triplet cost only requires an improved **relative** gap while the triplet remains active. The positive’s distance to the moving anchor can even increase. We will calculate such a case in Example 4.

<!-- page -->

### 5.7 What scale can hide

Suppose an encoder already places the positive closer than the negative. Let $\Delta=S(a,n)-S(a,p)>0$. Multiply all embeddings by a common scalar $c>0$. The distances scale by $c$, so the squared distances scale by $c^2$. The new triplet loss is

$$
\begin{aligned}
T_c&=[c^2S(a,p)-c^2S(a,n)+\alpha]_+\\
&=[\alpha-c^2\Delta]_+.
\end{aligned}
$$

The positive’s rank is unchanged. Yet the loss can vanish. Set $\alpha-c^2\Delta\le0$, giving $\alpha\le c^2\Delta$, then $c^2\ge\alpha/\Delta$. Thus any $c\ge\sqrt{\alpha/\Delta}$ suffices. When $\Delta\le0$ scaling up cannot fix the order. A pair model also pays for stretching any match with nonzero separation.

### What unit normalization buys us

Set $\hat u=u/\lVert u\rVert_2$ and $\hat v=v/\lVert v\rVert_2$ for nonzero vectors. Their cosine similarity is $s=\hat u\cdot\hat v$. Expand the squared separation.

$$
\begin{aligned}
S(\hat u,\hat v)
&=\hat u\cdot\hat u-2\hat u\cdot\hat v+\hat v\cdot\hat v\\
&=1-2s+1=2-2s.
\end{aligned}
$$

This square is nonnegative, so $s\le1$. The squared length of $\hat u+\hat v$ is $2+2s\ge0$, so $s\ge-1$. Therefore $0\le S\le4$ and $0\le D\le2$. Ranking normalized candidates by smaller Euclidean distance is equivalent to ranking them by larger cosine.

With unit triplet embeddings let $s_p=a\cdot p$ and $s_n=a\cdot n$. Then

$$
T=[(2-2s_p)-(2-2s_n)+\alpha]_+
=[\alpha-2(s_p-s_n)]_+.
$$

Zero loss requires $s_p-s_n\ge\alpha/2$. A pair margin above 2 or a squared triplet margin above 4 is impossible on unit vectors. Even a smaller margin can be impossible for many competing designs, as Exercise 9 shows.

<!-- page -->

### 5.8 Pass a derivative through normalization

For a nonzero vector $z$ let $b=\lVert z\rVert_2$ and $u=z/b$. Suppose a loss depends on $u$, and let $g_j=\partial L/\partial u_j$ be the known derivatives at the output. We need derivatives with respect to the input $z$. We will use the **product rule**, which differentiates a product by differentiating each factor in turn and adding.

Write $\delta_{jl}$ as 1 when coordinates $j,l$ are the same and 0 otherwise. This is $\partial z_j/\partial z_l$. Section 5.2 with the second point fixed at the origin gives $\partial b/\partial z_l=z_l/b$. Thus

$$
\begin{aligned}
\frac{\partial u_j}{\partial z_l}
&=\frac{\partial}{\partial z_l}(z_j b^{-1})\\
&=\delta_{jl} b^{-1}+z_j(-b^{-2})\frac{z_l}{b}\\
&=\frac{\delta_{jl}}b-\frac{z_jz_l}{b^3}
=\frac{\delta_{jl}-u_ju_l}{b}.
\end{aligned}
$$

Add the contributions through every output coordinate.

$$
\begin{aligned}
\frac{\partial L}{\partial z_l}
&=\sum_j g_j\frac{\partial u_j}{\partial z_l}\\
&=\frac1b\left(\sum_j g_j\delta_{jl}-u_l\sum_j g_ju_j\right)\\
&=\frac{g_l-u_l(g\cdot u)}{b}.
\end{aligned}
$$

In vector form the gradient is $(g-u(g\cdot u))/b$. Dot it with $u$ and the numerator becomes $g\cdot u-(u\cdot u)(g\cdot u)=0$. The gradient is perpendicular to $u$, so to first order it changes direction. This agrees with the fact that multiplying $z$ by a positive scalar leaves its normalized output unchanged.

For example, if $z=(3,0)$ and $g=(2,6)$, then $b=3$, $u=(1,0)$ and $g\cdot u=2$. The gradient is $[(2,6)-(2,0)]/3=(0,2)$. The first component disappears completely.

<!-- page -->

### 5.9 Count comparisons before choosing how to sample

Let a batch contain $B$ photos of $R$ designs. Design $j$ has $b_j$ photos, so $\sum_{j=1}^R b_j=B$. Assume the only matches are distinct photos of the same design.

**Unordered pairs.** Choose the first photo in $B$ ways and the second in $B-1$ ways. Either order gives the same pair cost, so divide by two. In a single design, do the same calculation with $b_j$. Thus

$$
\begin{aligned}
M_{\rm all}&=B(B-1)/2,\\
M_{\rm same}&=\sum_{j=1}^R b_j(b_j-1)/2,\\
M_{\rm different}&=M_{\rm all}-M_{\rm same}.
\end{aligned}
$$

**Ordered triplets.** For design $j$, choose an anchor in $b_j$ ways. There are $b_j-1$ other positives and $B-b_j$ negatives. A change of anchor can change the distances, so retain both orders for a matching pair. The total is

$$
M_{\rm triplet}=\sum_{j=1}^R b_j(b_j-1)(B-b_j).
$$

A design with one photo cannot supply an anchor and a positive. Its photo can be a negative. If there is just one design, the last factor vanishes for every anchor.

### Different averages can train different models

Suppose a batch contains three matching pairs and twelve different pairs. Let their mean losses be $A$ and $B_0$ respectively. Averaging all fifteen gives

$$
\frac{3A+12B_0}{15}=\frac15 A+\frac45 B_0.
$$

Choosing the relationship with equal probability and then a pair uniformly from that group gives expected loss $(A+B_0)/2$. For $A=2$ and $B_0=1/6$, the first expression is $(6+2)/15=8/15$. The second is $(2+1/6)/2=13/12$.

A **sampler** specifies how comparisons are chosen. A sampler that gives each relationship half the draws places more weight on matches in this example. Record the choice as part of the objective.

<!-- page -->

### 5.10 Choose negatives that teach the intended relationship

For a fixed anchor and positive define the gap $\Delta=S(a,n)-S(a,p)$. We have $T=[\alpha-\Delta]_+$. Choosing negatives by their scores is called **negative mining**. We will use these conventions, including the tie at zero.

| Negative type | Gap | Consequence |
|:--|:--|:--|
| Hard | $\Delta\le0$ | Negative wins or ties. Cost at least $\alpha$. |
| Semi-hard | $0<\Delta<\alpha$ | Correct order, insufficient lead. |
| Easy | $\Delta\ge\alpha$ | The requested lead is satisfied. |

For example, with $S(a,p)=1$ and $\alpha=1$, negative squared distances $0.25,1,1.5,2,4$ give gaps $-0.75,0,0.5,1,3$. Their losses are $1.75,1,0.5,0,0$. Once the anchor and positive are fixed, the nearest eligible negative gives the greatest violation because it makes the subtracted distance smallest.

### What is eligible?

A **false negative in training** is a pair treated as different even though it should match for the task. Two listings may show the very same mug. Treating every other listing as a negative would teach the encoder to push those images apart. This matters especially when the nearest rival is chosen repeatedly.

In one approach to selecting difficult triplets inside a batch, choose the farthest valid positive and nearest valid negative for each anchor. For any valid $p,n$ the first raises $S(a,p)$ as far as possible and the second lowers $S(a,n)$ as far as possible. Their combination maximizes $t$ when both choices can be made independently. Skip an anchor with no legal positive or negative.

**A cost with no active terms.** Suppose only two of ten triplets have nonzero cost and their costs are 1 and 3. The mean over all is $4/10=0.4$. Averaging only active terms gives $4/2=2$. The scale of the gradient differs by a factor of five away from switches. If no terms are active, the first mean is zero. A mean over zero selected terms is undefined. Define what training does in that case.

Our small example enumerates the full lists. For a large catalog the number of triplets can grow roughly as the cube of batch size, so sampling decisions affect time as well as learning.

<!-- page -->

### 5.11 Carry the gradients back through shared weights

Let $G_{ij}=\partial L/\partial Z_{ij}$ be the derivative of the mean loss with respect to the $j$th coordinate of photo $i$. We first add the derivatives wherever the photo appears. If $L=(L_1+\cdots+L_M)/M$, then

$$
G_{ij}=\frac1M\sum_{b=1}^M\frac{\partial L_b}{\partial Z_{ij}}.
$$

Terms that omit that photo contribute zero. A pair in which the photo is the second endpoint contributes the second endpoint derivative. Triplets require the same care about roles.

Now differentiate $Z_{ij}=\sum_{l=1}^d X_{il}W_{lj}$. Pick feature $r$ and output coordinate $s$. The inputs are fixed. Among the terms in this sum, only one can involve weight $W_{rs}$, and only when $j=s$. Therefore

$$
\frac{\partial Z_{ij}}{\partial W_{rs}}
=\sum_{l=1}^d X_{il}\delta_{lr}\delta_{js}
=X_{ir}\delta_{js}.
$$

The chain rule adds every path through every embedding.

$$
\begin{aligned}
\frac{\partial L}{\partial W_{rs}}
&=\sum_{i=1}^B\sum_{j=1}^k
\frac{\partial L}{\partial Z_{ij}}\frac{\partial Z_{ij}}{\partial W_{rs}}\\
&=\sum_i\sum_j G_{ij}X_{ir}\delta_{js}\\
&=\sum_i X_{ir}G_{is}
=\sum_i (X^\top)_{ri}G_{is}.
\end{aligned}
$$

The final sum is the $(r,s)$ entry of a matrix product. Thus $\nabla_W L=X^\top G$. Its shape is $(d\times B)(B\times k)=d\times k$, the same as $W$. Divide by $M$ only once. The code will accumulate sums into a matrix first and divide after multiplication.

If we add the same vector $b$ to every embedding, then $(u+b)-(v+b)=u-v$. A shared output offset cannot change these raw distance losses. This is why the linear example omits an offset. Normalizing after adding an offset could change the directions, so that is a different calculation.

<!-- page -->

### 5.12 A shortcut for hand calculations with a linear encoder

We can get the same weight gradient without writing one gradient row per photo. Let $h=x_u-x_v$ be the difference of two input rows, and let $r=u-v=x_uW-x_vW=hW$. Entry $r_j$ is $\sum_l h_l W_{lj}$. From the same single-coordinate calculation, $\partial r_j/\partial W_{ls}=h_l\delta_{js}$.

Let $g_j=\partial C/\partial r_j$. For one pair,

$$
\frac{\partial C}{\partial W_{ls}}
=\sum_j g_j h_l\delta_{js}=h_l g_s,
\qquad \nabla_W C=h^\top g.
$$

The matrix $h^\top g$ is an **outer product**. It pairs every feature of $h$ with every entry of $g$. For a match $g=r$. For an active nonmatch with $D>0$, $g=(D-m)r/D$. In particular, when $W$ is the identity, $r=h$ and a matching pair contributes $h^\top h$.

For an active triplet let $h_p=x_a-x_p$ and $h_n=x_a-x_n$. The two squared separations have displacement gradients $2h_pW$ and $2h_nW$. The negative term is subtracted. Thus

$$
\begin{aligned}
\nabla_W T
&=h_p^\top(2h_pW)-h_n^\top(2h_nW)\\
&=2(h_p^\top h_p-h_n^\top h_n)W.
\end{aligned}
$$

For an inactive triplet we use zero. Sum these matrices over comparisons and divide by the comparison count. Examples 5 and 6 will exploit this shortcut.

### When every photograph goes to the same point

**Collapse** means the encoder maps all inputs to a common representation. At $W=0$ every triplet has $a=p=n=0$, so $T=\alpha>0$, yet all three formulas in Section 5.6 give zero gradients. The loss detects a bad arrangement, but a first derivative cannot tell the encoder how to break the tie.

The pair penalty also charges a cost for every negative at collapse. With the zero convention in Section 5.3 it gives no update there. We start at the identity matrix so the two input measurements survive the first forward calculation.

<!-- page -->

### 5.13 Derive the softmax contrastive loss

Suppose the anchor has one designated positive among $K$ candidates. Treat the index $c$ of the correct candidate as a categorical observation. For scores $s_j$ and temperature $\tau>0$, let $Z_\tau=\sum_j e^{s_j/\tau}$ denote the sum of exponential weights. Apply the log rules from Section 2.

$$
\begin{aligned}
L_{\rm NCE}
&=-\ln\frac{e^{s_c/\tau}}{Z_\tau}
=\ln Z_\tau-\frac{s_c}{\tau}\\
&=\ln\left(\frac{\sum_j e^{s_j/\tau}}{e^{s_c/\tau}}\right)
=\ln\left(\sum_j e^{(s_j-s_c)/\tau}\right)\\
&=\ln\left(1+\sum_{j\ne c}e^{(s_j-s_c)/\tau}\right).
\end{aligned}
$$

The term for the correct position is $e^0=1$. A negative with a score far below the positive adds little to the loss. A competitive rival adds more. With at least two candidates and finite scores all exponential weights are positive, so this cost never switches completely off in exact arithmetic.

### Differentiate with respect to each similarity

Only one term in $Z_\tau$ depends on $s_j$, and $\partial(s_j/\tau)/\partial s_j=1/\tau$. Therefore

$$
\begin{aligned}
\frac{\partial Z_\tau}{\partial s_j}
&=\frac1\tau e^{s_j/\tau},\\
\frac{\partial L_{\rm NCE}}{\partial s_j}
&=\frac1{Z_\tau}\frac{e^{s_j/\tau}}{\tau}
-\frac{\delta_{jc}}{\tau}
=\frac{q_j-\delta_{jc}}{\tau}.
\end{aligned}
$$

The positive gets a negative derivative, each rival a positive one. Their sum is $(1-1)/\tau=0$. A strong rival with twice the probability gets twice the score derivative.

For any two scores, $q_j/q_l=e^{(s_j-s_l)/\tau}$. Reducing a positive temperature amplifies this ratio when $s_j>s_l$. It also multiplies the derivative expression by a larger $1/\tau$. The probabilities themselves change, so individual gradient magnitudes need not all grow. Exercise 5 studies a confident mistake.

<!-- page -->

### 5.14 From candidate probabilities back to embeddings

Suppose the similarities are dot products $s_j=a\cdot v_j$, with $a$ the query vector and $v_j$ candidate $j$. Write $b_j=(q_j-\delta_{jc})/\tau$. For coordinate $l$, expand $s_j=\sum_r a_r(v_j)_r$. Only the term with $r=l$ changes when $a_l$ changes. Its derivative is $(v_j)_l$. For a change to $(v_j)_l$ the derivative is $a_l$.

By the chain rule,

$$
\begin{aligned}
\nabla_a L_{\rm NCE}&=\sum_j b_j v_j\\
&=\frac1\tau\left(\sum_j q_j v_j-v_c\right),\\
\nabla_{v_j} L_{\rm NCE}&=b_j a.
\end{aligned}
$$

Here the vectors in the candidate list are treated as separate inputs. If several arise from the same weights, accumulate all those paths. For cosine scores, take $a$ and $v_j$ to be the unit vectors first, then pass the gradients through normalization as in Section 5.8.

### One negative connects the two views

With just one positive and one negative, let $d=s_p-s_n$ be the positive’s similarity lead. The candidate loss becomes

$$
L_{\rm NCE}=\ln(1+e^{(s_n-s_p)/\tau})=\ln(1+e^{-d/\tau}).
$$

This is the binary loss of Chapter 7 for a positive label and logit $d/\tau$. The probability of choosing the positive is $1/(1+e^{-d/\tau})$. With unit vectors the squared triplet cost is $[\alpha-2d]_+$. Both reward a growing lead. Only the latter sets a finite lead at which the cost vanishes.

**What exactly did the label say?** If two gallery photos would both be acceptable, describing just one as correct gives the other a positive score derivative, pushing it down. The remedy depends on the intended observation. We might remove duplicates, treat several photos as a valid set or average several separate choices. Exercise 10 derives why those last two objectives differ.

This distinction is part of model design. A change of background may preserve a mug’s identity, while changing the printed pattern may destroy it. An augmentation policy states which information should survive the training process.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy — the same points with opposite labels

**Question.** Let $u=(1,1)$ and $v=(1,2.5)$. Take pair margin $m=2$ and learning rate $\eta=1/4$. What happens after one simultaneous update if the photos match? What if they differ?

**Step 1. Measure the separation.** Subtract the two points in order. The displacement is $r=(1-1,1-2.5)=(0,-1.5)$. Its squared length is $0^2+(-1.5)^2=2.25$, so $D=1.5$.

**Step 2. Label them a match.** The loss is $D^2/2=2.25/2=1.125$. The derivatives are $r$ and $-r$. Subtract one quarter of each.

$$
\begin{aligned}
u'&=(1,1)-\tfrac14(0,-1.5)=(1,1.375),\\
v'&=(1,2.5)-\tfrac14(0,1.5)=(1,2.125).
\end{aligned}
$$

The new distance is $2.125-1.375=0.75$. The loss is $0.75^2/2=0.28125$. Halving the distance divides this loss by four.

**Step 3. Start again with a different-pair label.** The original shortfall is $2-1.5=0.5$, giving loss $0.5^2/2=0.125$. The displacement direction is $r/D=(0,-1)$. Multiply by $D-m=-0.5$ to get the first endpoint derivative $(0,0.5)$. The other endpoint gets $(0,-0.5)$.

$$
\begin{aligned}
u'&=(1,1)-\tfrac14(0,0.5)=(1,0.875),\\
v'&=(1,2.5)-\tfrac14(0,-0.5)=(1,2.625).
\end{aligned}
$$

The new distance is $2.625-0.875=1.75$. The remaining shortfall is $2-1.75=0.25$, giving a new loss of $0.25^2/2=0.03125$.

**Check.** The midpoint’s second coordinate is $(1+2.5)/2=1.75$. Both updates preserve it. The same initial point pair moves in opposite directions depending on which relationship the label describes.

<!-- page -->

### Example 2 · Medium — choose one of three views

**Question.** A query has raw vector $(2,0)$. Its correct catalog view has vector $(3,0)$. Rivals have vectors $(0,2)$ and $(-4,0)$. Find the cosine scores, the softmax contrastive cost and the score derivatives for $\tau=1/\ln2$.

**Step 1. Remove length.** The four lengths are 2, 3, 2 and 4. Dividing each vector by its own length gives the unit query $(1,0)$ and candidates $(1,0),(0,1),(-1,0)$. Dotting each candidate with the query selects the first coordinate. The scores in order are $[1,0,-1]$.

**Step 2. Apply temperature and exponentiate.** Dividing by $1/\ln2$ multiplies by $\ln2$. Thus the scaled scores are $[\ln2,0,-\ln2]$. Their exponentials are $[2,1,1/2]$, with sum $2+1+1/2=7/2$. Divide each weight by that sum.

$$
q=\left[\frac{2}{7/2},\frac{1}{7/2},\frac{1/2}{7/2}\right]
=\left[\frac47,\frac27,\frac17\right].
$$

**Step 3. Score the correct choice.** The first candidate is the positive. Its cost is $-\ln(4/7)=\ln(7/4)\approx0.559616$. The top-ranked photo is correct, yet there is still a loss.

**Step 4. Differentiate the scores.** Subtract the one-hot vector, the list with a one at the correct position and zeros elsewhere. Divide by $\tau$.

$$
\begin{aligned}
\nabla_s L_{\rm NCE}
&=\ln2\left[\frac47-1,\frac27-0,\frac17-0\right]\\
&=\frac{\ln2}{7}[-3,2,1]\\
&\approx[-0.297063,0.198042,0.099021].
\end{aligned}
$$

The rival at right angles receives twice the score derivative of the opposite rival. But the aligned positive already has cosine 1. Its vector cannot rotate to raise that score further. Section 5.8 removes the parallel component of its gradient. This is why a nonzero derivative with respect to a score need not imply a nonzero derivative with respect to its underlying vector.

<!-- page -->

### Example 3 · Medium — move a whole triplet

**Question.** The anchor, positive and negative start at $a=(0,0)$, $p=(2,0)$ and $n=(0,1)$. Use squared margin $\alpha=1$ and learning rate $\eta=0.1$. Can one step repair the ranking? Can it also satisfy the margin?

**Step 1. Compute the two squared distances.**

$$
\begin{aligned}
S(a,p)&=(0-2)^2+(0-0)^2=4,\\
S(a,n)&=(0-0)^2+(0-1)^2=1,\\
T&=[4-1+1]_+=4.
\end{aligned}
$$

The wrong photo is closer. The violation is positive, so all three active derivatives apply.

**Step 2. Work out the gradient for each role.**

$$
\begin{aligned}
\nabla_a T&=2(n-p)=2(0-2,1-0)=(-4,2),\\
\nabla_p T&=2(p-a)=2(2-0,0-0)=(4,0),\\
\nabla_n T&=2(a-n)=2(0-0,0-1)=(0,-2).
\end{aligned}
$$

The sum is $(-4+4+0,2+0-2)=(0,0)$.

**Step 3. Update all three points using their original values.**

$$
\begin{aligned}
a'&=(0,0)-0.1(-4,2)=(0.4,-0.2),\\
p'&=(2,0)-0.1(4,0)=(1.6,0),\\
n'&=(0,1)-0.1(0,-2)=(0,1.2).
\end{aligned}
$$

**Step 4. Measure the new arrangement.**

$$
\begin{aligned}
S(a',p')&=(0.4-1.6)^2+(-0.2-0)^2=1.44+0.04=1.48,\\
S(a',n')&=(0.4-0)^2+(-0.2-1.2)^2=0.16+1.96=2.12,\\
T'&=[1.48-2.12+1]_+=[0.36]_+=0.36.
\end{aligned}
$$

The positive is closer now. Its lead is $2.12-1.48=0.64$. The ranking is right, but the requested lead of 1 is still short by 0.36.

<!-- page -->

### Example 3 continued · Read the geometry

![Before and after the triplet update. The anchor moves right and down, the positive moves left and the negative moves up. The positive becomes closer than the negative.](figures/ch10-triplet.svg)

Check where the three points balance. Their **centroid** is their coordinate-wise mean. Before the update their coordinate sum is $(0+2+0,0+0+1)=(2,1)$. Afterward it is $(0.4+1.6+0,-0.2+0+1.2)=(2,1)$. Dividing either by three gives the same centroid $(2/3,1/3)$. This checks that we moved all three points using the same original coordinates.

### Example 4 · Medium to hard — the positive can move farther away

**Question.** On a number line take $a=0,p=1,n=4$. Use $\alpha=16$ and $\eta=0.05$. Do matching embeddings always move closer in an active triplet?

**Step 1. Check activity.** The squared distances are 1 and 16. The loss is $[1-16+16]_+=1$. The positive already wins, but its lead is one unit short.

**Step 2. Compute the moves.** The derivatives are $2(4-1)=6$, $2(1-0)=2$ and $2(0-4)=-8$. Hence $a'=0-0.05(6)=-0.3$, $p'=1-0.05(2)=0.9$ and $n'=4-0.05(-8)=4.4$.

**Step 3. Read the result.** The positive moved toward the old anchor, but the anchor moved farther left. Their distance grew from 1 to $0.9-(-0.3)=1.2$. The negative distance grew from 4 to $4.4-(-0.3)=4.7$. The new loss is $[1.2^2-4.7^2+16]_+=[1.44-22.09+16]_+=0$. The relative requirement is satisfied despite the larger matching distance.

<!-- page -->

### Example 5 · Hard — train a pair model from six photos

**Question.** The catalog supplies two views of each of three designs, A, B and C. Start with the identity matrix $W_0$, so each embedding equals its input. With margin $m=2$, find the mean cost and take the first shared-weight step at rate $1/4$.

| Design | Row numbers in Python | First view | Second view |
|:--|:--|:--|:--|
| A | 0 and 1 | $(0,0)$ | $(0,2)$ |
| B | 2 and 3 | $(1,0)$ | $(1,2)$ |
| C | 4 and 5 | $(2,0)$ | $(2,2)$ |

These are synthetic descriptors. Both views have the same design measurement and different background measurements. The first position here is a numerical feature. In the project, different photos of one design will have slightly different first coordinates.

**Step 1. Count the pairs.** There are $6(5)/2=15$ unordered pairs. Each design has one match, giving three matches and twelve different pairs.

**Step 2. Separate different pairs by their coordinate gaps.** A and B are one design unit apart, as are B and C. Each of those design pairs gives $2\cdot2=4$ combinations of views. Half have the same background. The A and C designs are two units apart and give another four combinations. The table uses absolute gaps in the two coordinates.

| Relationship | Gaps | Count | $D$ | Cost each |
|:--|:--|--:|--:|--:|
| Same design | $(0,2)$ | 3 | 2 | $2^2/2=2$ |
| Adjacent, same background | $(1,0)$ | 4 | 1 | $(2-1)^2/2=1/2$ |
| Adjacent, changed background | $(1,2)$ | 4 | $\sqrt5$ | 0 |
| Outer, same background | $(2,0)$ | 2 | 2 | 0 |
| Outer, changed background | $(2,2)$ | 2 | $\sqrt8$ | 0 |

**Step 3. Form the mean.** The counts sum to $3+4+4+2+2=15$. Only the first two rows have positive cost.

$$
L_{\rm pair}(W_0)=\frac{3(2)+4(1/2)+4(0)+2(0)+2(0)}{15}
=\frac{8}{15}\approx0.533333.
$$

<!-- page -->

### Example 5 continued · Compute all four weight derivatives

**Step 4. Find a match contribution.** At the identity matrix, the input difference $h$ is also the embedding displacement. Take $h=(0,-2)$ for the first pair. The derivative of the matching loss with respect to displacement is $g=h$. Use the outer product from Section 5.12.

$$
h^\top g=
\begin{bmatrix}0\\-2\end{bmatrix}
\begin{bmatrix}0&-2\end{bmatrix}
=\begin{bmatrix}0&0\\0&4\end{bmatrix}.
$$

Each of the three matches contributes the same matrix. Reversing a pair would reverse both signs in the product and leave the matrix unchanged.

**Step 5. Find an active different-pair contribution.** For $h=(-1,0)$, $D=1$ and $m=2$. The derivative is $g=(1-2)(-1,0)/1=(1,0)$. Thus

$$
h^\top g=
\begin{bmatrix}-1\\0\end{bmatrix}
\begin{bmatrix}1&0\end{bmatrix}
=\begin{bmatrix}-1&0\\0&0\end{bmatrix}.
$$

Four different pairs contribute that matrix. The remaining eight contribute zero, including the two at $D=m$.

**Step 6. Average and update.** Denote the gradient at the start by $G_0$.

$$
\begin{aligned}
G_0&=\frac1{15}\left(
3\begin{bmatrix}0&0\\0&4\end{bmatrix}
+4\begin{bmatrix}-1&0\\0&0\end{bmatrix}\right)
=\begin{bmatrix}-4/15&0\\0&4/5\end{bmatrix},\\
W_1&=\begin{bmatrix}1&0\\0&1\end{bmatrix}-\frac14G_0
=\begin{bmatrix}1+1/15&0\\0&1-1/5\end{bmatrix}
=\begin{bmatrix}16/15&0\\0&4/5\end{bmatrix}.
\end{aligned}
$$

The background gap for a match falls from 2 to $2(4/5)=1.6$. The distance between adjacent designs on the same background grows from 1 to $16/15$. A different pair with original gaps $(1,2)$ now has distance $\sqrt{(16/15)^2+(8/5)^2}\approx1.923$. That is below 2. Its penalty has switched on. We must recompute which terms contribute after each update.

<!-- page -->

### Example 6 · Hard — why the triplet model stops early

**Question.** Use the same six photos and the same initial identity matrix. Now use all ordered triplets with squared margin $\alpha=1$. Take two steps at rate $1/8$. What background information survives?

**Step 1. Count and group the triplets.** Each of the six anchors has exactly one other photo of its design and four negatives. There are $6(1)(4)=24$ ordered triplets. Every positive has squared separation 4. Each unordered different pair in Example 5 supplies two choices of anchor direction. This doubles its count in the following table.

| Negative gaps | Count | $S(a,n)$ | $t=4-S(a,n)+1$ | Cost each |
|:--|--:|--:|--:|--:|
| $(1,0)$ | 8 | 1 | 4 | 4 |
| $(1,2)$ | 8 | 5 | 0 | 0 |
| $(2,0)$ | 4 | 4 | 1 | 1 |
| $(2,2)$ | 4 | 8 | $-3$ | 0 |

The initial mean cost is $[8(4)+4(1)]/24=36/24=1.5$. We use zero slope at the eight hinge ties.

**Step 2. Differentiate one active triplet of each kind.** The positive difference has coordinates $(0,\pm2)$. Here $\pm$ means either sign. The active negatives have gaps $(1,0)$ or $(2,0)$. Write $d$ for their first gap. At the identity matrix, the outer-product formula gives

$$
2\left(\begin{bmatrix}0&0\\0&4\end{bmatrix}
-\begin{bmatrix}d^2&0\\0&0\end{bmatrix}\right)
=\begin{bmatrix}-2d^2&0\\0&8\end{bmatrix}.
$$

**Step 3. Take the first step.** The two diagonal derivatives are

$$
\frac{8(-2)+4(-8)}{24}=-2,\qquad
\frac{8(8)+4(8)}{24}=4.
$$

The other entries are zero. Subtracting one eighth of this gradient from the identity yields diagonal entries $1-(-2)/8=5/4$ and $1-4/8=1/2$. The first step already favors the design feature over the background.

<!-- page -->

### Example 6 continued · Prove that every later update is zero

**Step 4. Recompute the violations.** Let $w$ and $b$ denote the two diagonal weights for design and background. At $w=5/4,b=1/2$, the positive squared distance is $(2b)^2=1$. For a negative with original gaps $(d,e)$ the new squared distance is $d^2w^2+e^2b^2$.

| Gaps | Negative square | Violation $1-S(a,n)+1$ |
|:--|--:|--:|
| $(1,0)$ | $25/16$ | $7/16$ |
| $(1,2)$ | $25/16+1=41/16$ | $-9/16$ |
| $(2,0)$ | $4(25/16)=25/4$ | $-17/4$ |
| $(2,2)$ | $25/4+1=29/4$ | $-21/4$ |

Only the eight triplets in the first row are active. The mean loss is $8(7/16)/24=7/48\approx0.145833$.

**Step 5. Differentiate and step again.** Each active term equals $4b^2-w^2+1$, with derivatives $-2w$ and $8b$. The same outer products as before keep off-diagonal derivatives zero. The fraction of active terms is $8/24=1/3$. Thus

$$
\begin{aligned}
\partial L/\partial w&=-2(5/4)/3=-5/6,\\
\partial L/\partial b&=8(1/2)/3=4/3,\\
w_{\rm new}&=5/4-(1/8)(-5/6)=60/48+5/48=65/48,\\
b_{\rm new}&=1/2-(1/8)(4/3)=1/2-1/6=1/3.
\end{aligned}
$$

**Step 6. Check even the closest rival.** The matching squared distance is $(2/3)^2=4/9$. Any negative must differ by at least one design unit, so its square is at least $(65/48)^2=4225/2304$. Even the largest violation is at most

$$
4/9-4225/2304+1=(1024-4225+2304)/2304=-897/2304<0.
$$

Every hinge is off. With the same data and plain gradient descent, every later step leaves the weights fixed. The background gap is still $2/3$. The triplet objective has no reason to erase it.

<!-- page -->

## 7. Python · Train one encoder two ways

### 7.1 NumPy from scratch · Make the comparison lists

Run the blocks in order in one notebook. We need NumPy and the CPU version of PyTorch. Our observations are synthetic two-number descriptions of photos. The first number measures a design feature, the second a background feature. The design names are labels used to construct the comparisons. They are never extra input columns.

An array’s **shape** lists its dimension lengths. We use shape `(number of photos, number of features)` for the input matrix. A Python position starts at zero. We will use the same row order throughout.

```python
import numpy as np

X = np.array([[0., 0.], [0., 2.],
              [1., 0.], [1., 2.],
              [2., 0.], [2., 2.]])
ids = np.array(["A", "A", "B", "B", "C", "C"])

def comparisons(ids):
    ids = np.asarray(ids)
    if ids.ndim != 1 or not len(ids):
        raise ValueError("Use a nonempty vector of design IDs")
    i, j = np.triu_indices(len(ids), k=1)
    match = ids[i] == ids[j]
    triples = [(a, p, n) for a in range(len(ids))
               for p in np.flatnonzero(ids == ids[a]) if p != a
               for n in np.flatnonzero(ids != ids[a])]
    if not triples:
        raise ValueError("Need a match and another design")
    return (i, j, match), tuple(np.array(triples).T)

pairs, triples = comparisons(ids)
print(len(pairs[0]), pairs[2].sum(), len(triples[0]))
print(np.column_stack(triples)[:4])
```

Expected output

```text
15 3 24
[[0 1 2]
 [0 1 3]
 [0 1 4]
 [0 1 5]]
```

`np.triu_indices` takes the entries strictly above the diagonal when `k=1`. Each unordered pair appears once. `np.flatnonzero` returns the positions passing a test. The three arrays in `triples` give anchor, positive and negative positions. The first four rows all use the same anchor and positive. Each candidate from B or C takes a turn as the negative.

<!-- page -->

### 7.2 NumPy · Pair costs and both endpoint gradients

Use matrices with one comparison per row. Each helper assumes real inputs with moderate magnitudes. The checks reject mismatched shapes, empty arrays and nonfinite entries. A Boolean target must be true for a match or false for a different design.

```python
def rows(*arrays):
    out = tuple(np.asarray(x, dtype=float) for x in arrays)
    shape = out[0].shape
    if len(shape) != 2 or min(shape) == 0:
        raise ValueError("Expected nonempty matrices")
    if any(x.shape != shape or not np.isfinite(x).all()
           for x in out):
        raise ValueError("Use matching finite matrices")
    return out

def positive(x):
    if not np.isscalar(x) or not np.isfinite(x) or x <= 0:
        raise ValueError("Expected a positive finite scalar")

def pair_rows(u, v, match, m=2.):
    u, v = rows(u, v)
    positive(m)
    match = np.asarray(match)
    if match.shape != (len(u),) or match.dtype.kind != "b":
        raise ValueError("Use one Boolean per pair")
    r = u - v
    D = np.sqrt(np.sum(r*r, axis=1))
    gap = np.maximum(m-D, 0.)
    costs = np.where(match, D**2, gap**2) / 2
    slope = np.where(match, D, -gap)
    factor = np.divide(slope, D, out=np.zeros_like(D),
                       where=D > 0)
    gu = factor[:, None] * r
    return costs, gu, -gu
```

`axis=1` sums across coordinates. The expression `factor[:, None]` turns a vector of row factors into a column. NumPy then multiplies every coordinate of a row by that row’s factor. This automatic alignment of compatible shapes is called **broadcasting**.

At zero distance the division is skipped. A matching pair has true gradient zero there. For coincident nonmatches we return zero by convention and will explicitly test that case. The individual costs and derivatives returned here have not been divided by the number of comparisons.

<!-- page -->

### 7.3 NumPy · Three roles and one switch

For triplets we work entirely in squared distances. Define the violation before the hinge for each row. We use the derivative of the active expression only where that violation is strictly positive. At equality this code takes the zero slope.

```python
def triplet_rows(a, p, n, alpha=1.):
    a, p, n = rows(a, p, n)
    positive(alpha)
    ap, an = a-p, a-n
    raw = (ap*ap).sum(1) - (an*an).sum(1) + alpha
    on = (raw > 0)[:, None]
    ga = 2*(n-p)*on
    gp = 2*(p-a)*on
    gn = 2*(a-n)*on
    return np.maximum(raw, 0.), ga, gp, gn

a = np.array([[0., 0.]])
p = np.array([[2., 0.]])
n = np.array([[0., 1.]])
cost, ga, gp, gn = triplet_rows(a, p, n)
after = (a-0.1*ga, p-0.1*gp, n-0.1*gn)
print(cost, ga, gp, gn)
print(triplet_rows(*after)[0].round(6))
np.testing.assert_allclose(ga+gp+gn, 0.)
np.testing.assert_allclose(triplet_rows(*after)[0], 0.36)
```

Expected output

```text
[4.] [[-4.  2.]] [[4. 0.]] [[ 0. -2.]]
[0.36]
```

The three derivatives add to zero in each row, which checks translation invariance. The update reproduces the movement of the three free points in Example 3. For a shared encoder we need one more operation.

### A repeated photo needs all of its contributions

Photo 0 occurs as an anchor, as someone else’s positive and as a negative for other designs. Its final derivative is the sum from all those positions. NumPy’s `np.add.at` performs each addition, including when an index repeats. A single assignment using an array of repeated indices can silently discard contributions.

For example, if position 0 receives $[1,2]$ and $[3,4]$, we need $[4,6]$. We will accumulate into one row per photo before multiplying by the transpose of the input matrix.

<!-- page -->

### 7.4 NumPy · Differentiate the shared encoder

Use the comparison arrays made by `comparisons` for the same ordered rows as `X`. A batch here is the entire list for one objective. The function returns its mean cost and the gradient with respect to the shared weights.

```python
def objective(X, W, mode, batch, margin):
    Z = X @ W
    G = np.zeros_like(Z, dtype=float)
    if mode == "pair":
        i, j, same = batch
        loss, gi, gj = pair_rows(Z[i], Z[j], same, margin)
        np.add.at(G, i, gi)
        np.add.at(G, j, gj)
    elif mode == "triplet":
        a, p, n = batch
        loss, ga, gp, gn = triplet_rows(Z[a], Z[p], Z[n],
                                        margin)
        np.add.at(G, a, ga)
        np.add.at(G, p, gp)
        np.add.at(G, n, gn)
    else:
        raise ValueError("Unknown objective")
    return loss.mean(), X.T @ G / len(loss)

W0 = np.eye(2)
pair_args = ("pair", pairs, 2.)
trip_args = ("triplet", triples, 1.)
for args in (pair_args, trip_args):
    loss, g = objective(X, W0, *args)
    print(args[0], round(float(loss), 6))
    print(g.round(6))
```

Expected output

```text
pair 0.533333
[[-0.266667  0.      ]
 [ 0.        0.8     ]]
triplet 1.5
[[-2.  0.]
 [ 0.  4.]]
```

The symbol `@` performs matrix multiplication. `X.T` swaps rows and columns. The output gradient has the same shape as `W`. We divide by 15 or 24 because those are the terms in the two means. Dividing by six photos would change both update sizes.

The identity matrix `np.eye(2)` gives $XW_0=X$. We can compare every entry of the initial gradient with the arithmetic from Examples 5 and 6. The zero entries off the diagonal result from the symmetric training table. The code can also fit weights that mix the two features.

<!-- page -->

### 7.5 NumPy · Check the derivatives away from corners

A **central difference** estimates one derivative by adding a small $h$ to a weight in one copy and subtracting $h$ in another. The inputs differ by $2h$, so divide the change in loss by $2h$. Keep the comparison list fixed for both calls.

At the starting matrix some triplets lie exactly on the hinge. A central difference there can average slopes from opposite sides. Choose an asymmetric test matrix and verify a safe distance from each triplet switch.

```python
def numeric(X, W, args, h=1e-5):
    g = np.zeros_like(W, dtype=float)
    for pos in np.ndindex(W.shape):
        step = np.zeros_like(g)
        step[pos] = h
        high = objective(X, W+step, *args)[0]
        low = objective(X, W-step, *args)[0]
        g[pos] = (high-low) / (2*h)
    return g

probe = np.array([[0.83, -0.17], [0.13, 0.42]])
zp = X @ probe
ia, ip, inn = triples
sa = ((zp[ia]-zp[ip])**2).sum(1)
sn = ((zp[ia]-zp[inn])**2).sum(1)
print(round(float(np.min(np.abs(sa-sn+1))), 6))
for args in (pair_args, trip_args):
    _, exact = objective(X, probe, *args)
    estimate = numeric(X, probe, args)
    np.testing.assert_allclose(exact, estimate,
                               rtol=0, atol=1e-8)
    print(args[0], "passed")
```

Expected output

```text
0.1362
pair passed
triplet passed
```

`np.ndindex` visits every weight position. The tolerance allows a small absolute difference from rounding. On these small data the perturbation affects scores far less than the printed gap. The probe has distinct rows after encoding, so no negative pair lands at a collision either.

To diagnose a failed check, first compare the individual terms with the worked examples, then verify the sign, the division by the batch size and the handling of repeated positions.

<!-- page -->

### 7.6 NumPy · Train both models

Run 40 updates using the full comparison lists. A **checkpoint** is a saved copy of the current weights. We keep all 41 checkpoints, including the initial matrix, to compare with PyTorch.

```python
def fit_np(X, W0, args, rate, steps=40):
    W = W0.astype(float, copy=True)
    history = [W.copy()]
    for _ in range(steps):
        _, grad = objective(X, W, *args)
        W -= rate*grad
        history.append(W.copy())
    return np.stack(history)

pair_path = fit_np(X, W0, pair_args, 1/4)
trip_path = fit_np(X, W0, trip_args, 1/8)
for history, args in [(pair_path, pair_args),
                      (trip_path, trip_args)]:
    print(args[0])
    for t in [0, 1, 2, 10, 40]:
        W = history[t]
        value, _ = objective(X, W, *args)
        print(f"{t:2d}  {value:.7f}  {W[0,0]:.6f}  {W[1,1]:.6f}")
np.testing.assert_allclose(pair_path[1], np.diag([16/15, .8]))
np.testing.assert_allclose(trip_path[2], np.diag([65/48, 1/3]))
```

Columns give step number, mean cost and the two diagonal weights.

Expected output

```text
pair
 0  0.5333333  1.000000  1.000000
 1  0.3729395  1.066667  0.800000
 2  0.2791101  1.131738  0.648547
10  0.0461927  1.639297  0.198461
40  0.0000073  1.994802  0.000393
triplet
 0  1.5000000  1.000000  1.000000
 1  0.1458333  1.250000  0.500000
 2  0.0000000  1.354167  0.333333
10  0.0000000  1.354167  0.333333
40  0.0000000  1.354167  0.333333
```

The pair model almost removes the background coordinate. The triplet model stops changing after two steps, leaving a background weight of $1/3$. Its training orderings already have enough separation. A zero triplet loss and a small pair loss are on different scales. We will choose between the encoders using a common retrieval task.

<!-- page -->

### 7.7 NumPy · Rank negatives without picking the anchor

Consider a list of distances from one anchor to other designs. For a fixed positive, return all three categories of negative as **positions in the candidate list**. For equal positive and negative distances, our convention places the negative in the hard group. The hinge is satisfied at an exact gap of $\alpha$.

```python
def negative_groups(pos_sq, neg_sq, alpha):
    positive(alpha)
    d = np.asarray(neg_sq, dtype=float)
    if (not np.isscalar(pos_sq) or not np.isfinite(pos_sq)
            or pos_sq < 0 or d.ndim != 1 or d.size == 0
            or not np.isfinite(d).all() or (d < 0).any()):
        raise ValueError("Need finite squared distances")
    gap = d-pos_sq
    return (np.flatnonzero(gap <= 0),
            np.flatnonzero((gap > 0) & (gap < alpha)),
            np.flatnonzero(gap >= alpha))

groups = negative_groups(1., [0.25, 1., 1.5, 2., 4.], 1.)
print([g.tolist() for g in groups])

anchor = 0
other = np.flatnonzero(ids != ids[anchor])
dist2 = ((X[other]-X[anchor])**2).sum(1)
print(other, dist2)
print(other[dist2.argmin()])
```

Expected output

```text
[[0, 1], [2], [3, 4]]
[2 3 4 5] [1. 5. 4. 8.]
2
```

The first two candidates are hard, one is semi-hard and two are easy. In the photo example the available negatives for row 0 are rows 2 through 5. `argmin` identifies the first minimum in the filtered list. Indexing `other` converts that local position back to an original photo index.

Filtering by a different design excludes the anchor **and** its matching view. It also makes clear which labels the selection relies on. A mislabeled duplicate can appear extremely close, making the hardest candidate a poor choice. We keep all valid comparisons in the training loops so each update can be checked by hand.

<!-- page -->

### 7.8 NumPy · Normalize directions and score one candidate set

For the softmax version, take a vector of similarity scores for one query and a single correct candidate index. The **temperature** divides every score. Subtract the largest score before exponentiating so that no exponential exceeds one. The function returns the loss, the candidate probabilities and derivatives with respect to the original similarities.

```python
def unit_rows(X):
    X, = rows(X)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("A zero vector has no direction")
    return X / norms

def info_nce(scores, correct, tau):
    positive(tau)
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or s.size < 2 or not np.isfinite(s).all():
        raise ValueError("Expected two or more finite scores")
    if (not isinstance(correct, (int, np.integer))
            or isinstance(correct, bool)
            or not 0 <= correct < len(s)):
        raise ValueError("Invalid correct index")
    z = (s-s.max())/tau
    e = np.exp(z)
    prob = e/e.sum()
    grad = prob.copy()
    grad[correct] -= 1
    return np.log(e.sum())-z[correct], prob, grad/tau

query = unit_rows([[2., 0.]])
bank = unit_rows([[3., 0.], [0., 2.], [-4., 0.]])
similarity = (query @ bank.T)[0]
tau = 1/np.log(2.)
value, probs, dscore = info_nce(similarity, 0, tau)
print(similarity, probs.round(6))
print(round(float(value), 6), dscore.round(6))
```

Expected output

```text
[ 1.  0. -1.] [0.571429 0.285714 0.142857]
0.559616 [-0.297063  0.198042  0.099021]
```

The three scores are cosines. The query is a separate view, so it is absent from the bank. The first candidate is the positive. The first derivative is negative, so a descent step in the scores raises its similarity. The derivative for the closer rival has twice the size of the one for the opposite direction.

<!-- page -->

### 7.9 PyTorch from scratch · Keep the same conventions

A **tensor** is PyTorch’s array type. We use 64-bit floating point for coordinates and integers for indices. For this CPU notebook, convert the small comparison lists to tensors once per training run. These routines assume the same validated inputs as above.

```python
import torch
import torch.nn.functional as F

def real(x):
    return torch.as_tensor(x, dtype=torch.float64)

def tensor_args(args):
    mode, batch, margin = args
    return mode, tuple(torch.as_tensor(i) for i in batch), margin

def pair_t(u, v, same, m):
    D = torch.linalg.vector_norm(u-v, dim=1)
    return torch.where(same, D.square(),
                       (m-D).relu().square()) / 2

def squared(u, v):
    return (u-v).square().sum(dim=1)

def triplet_t(a, p, n, alpha):
    return (squared(a, p)-squared(a, n)+alpha).relu()

def objective_t(X, W, mode, batch, margin):
    Z = X @ W
    if mode == "pair":
        i, j, same = batch
        return pair_t(Z[i], Z[j], same, margin).mean()
    if mode == "triplet":
        i, j, k = batch
        return triplet_t(Z[i], Z[j], Z[k], margin).mean()
    raise ValueError("Unknown objective")
```

`dim=1` runs over coordinates. The operation `relu()` is the positive part $[t]_+=\max(0,t)$. At exactly zero its PyTorch derivative is zero. We chose the same rule for the triplet hinge in NumPy.

Indexing `Z` several times gives several routes from the weights to the final loss. PyTorch records these routes when we request derivatives. That will let it add the contributions for a repeated photo automatically. The complement of this convenience is a responsibility to verify which function we actually differentiated.

<!-- page -->

### 7.10 PyTorch · Check corners separately

**Automatic differentiation** applies the chain rule to recorded tensor operations. `requires_grad_()` asks PyTorch to record the computation for a tensor. `torch.autograd.grad` returns a tuple of requested derivatives. The trailing comma unpacks its only entry.

```python
for args in (pair_args, trip_args):
    for initial in (W0, probe):
        w = real(initial).clone().requires_grad_()
        val = objective_t(real(X), w, *tensor_args(args))
        dw, = torch.autograd.grad(val, w)
        ref, g = objective(X, initial, *args)
        torch.testing.assert_close(val, real(ref))
        torch.testing.assert_close(dw, real(g))
    print(args[0], "weight derivatives agree")

u = real([[0., 0.], [2., 0.]]).requires_grad_()
v = torch.zeros_like(u)
same = torch.tensor([False, False])
edge = pair_t(u, v, same, 2.)
du, = torch.autograd.grad(edge.sum(), u)
print(edge.detach().numpy())
print(du.numpy() + 0.)
```

Expected output

```text
pair weight derivatives agree
triplet weight derivatives agree
[2. 0.]
[[0. 0.]
 [0. 0.]]
```

The first negative pair coincides. The second lies exactly at the margin. Both return zero derivative vectors in this calculation, for different reasons. At $D=2$ the two sides of the squared penalty have matching zero slopes. At $D=0$ there is no unique direction away from the other point. The chosen software convention returns zero there even with cost 2.

Use a norm operation here. Directly differentiating `sqrt(sum(r*r))` at the origin can multiply a zero by an infinite intermediate derivative and produce an undefined result. A norm with a specified backward rule avoids that arithmetic, although it cannot pick a meaningful escape direction for a collapsed model.

`detach()` gives a view outside the recorded derivative computation so that we can print the values as a NumPy array. We do not change that view.

<!-- page -->

### 7.11 PyTorch · Match the library’s distance to the equation

The built-in `triplet_margin_loss` usually computes **unsquared** Euclidean distances when its norm order `p` is 2. Its `eps` option introduces a small numerical offset. For this comparison set it to zero. The function `triplet_margin_with_distance_loss` lets us supply our own distance function. We use the squared separation from the previous page.

```python
ta, tp, tn = real(a), real(p), real(n)
ordinary = F.triplet_margin_loss(
    ta, tp, tn, margin=1., p=2, eps=0., swap=False,
    reduction="none")
custom = F.triplet_margin_with_distance_loss(
    ta, tp, tn, distance_function=squared,
    margin=1., swap=False, reduction="none")
torch.testing.assert_close(custom, triplet_t(ta, tp, tn, 1.))
print(ordinary.item(), custom.item())
```

Expected output

```text
2.0 4.0
```

In both calls `swap=False` keeps the anchor as the reference for the negative distance. `reduction="none"` preserves one loss per row. The two distances from the anchor are 2 and 1, so the first answer is $[2-1+1]_+=2$. Squaring before subtracting gives $[4-1+1]_+=4$. The number 1 in the two margins is expressed in different units.

### Check the candidate loss from Section 7.8

Use Chapter 8’s categorical cross-entropy on one row of temperature-scaled scores. The label is the index of the matching candidate.

```python
st = real(similarity).clone().requires_grad_()
target = torch.tensor([0])
nce = F.cross_entropy(st[None, :]/tau, target)
ds, = torch.autograd.grad(nce, st)
torch.testing.assert_close(nce, real(value))
torch.testing.assert_close(ds, real(dscore))
print(round(nce.item(), 6), ds.numpy().round(6))
```

Expected output

```text
0.559616 [-0.297063  0.198042  0.099021]
```

These are derivatives with respect to the similarity scores. Continuing through a dot product and a normalization step requires the chain rule. That distinction matters at a pair of perfectly aligned unit vectors.

<!-- page -->

### 7.12 PyTorch · Compare every checkpoint

Use the same comparison lists, learning rates and initial matrix. The `backward()` operation adds derivatives into a field called `grad`. Clear that field before computing the next batch. Inside `no_grad()`, change the weights without recording the update as part of the next prediction.

```python
def fit_t(X, W0, args, rate, steps=40):
    features = real(X)
    W = real(W0).clone().requires_grad_()
    settings = tensor_args(args)
    saved = [W.detach().clone()]
    for _ in range(steps):
        W.grad = None
        loss = objective_t(features, W, *settings)
        loss.backward()
        with torch.no_grad():
            W -= rate*W.grad
            saved.append(W.clone())
    return torch.stack(saved).numpy()

for args, rate, reference in [(pair_args, 1/4, pair_path),
                              (trip_args, 1/8, trip_path)]:
    result = fit_t(X, W0, args, rate)
    np.testing.assert_allclose(result, reference,
                               rtol=0, atol=1e-12)
    print(args[0], result.shape)
    print(result[-1].diagonal().round(6))
np.testing.assert_array_equal(W0, np.eye(2))
```

Expected output

```text
pair (41, 2, 2)
[1.994802e+00 3.930000e-04]
triplet (41, 2, 2)
[1.354167 0.333333]
```

`clone()` makes a separate copy of the tensor. That matters both for the starting weights and for the snapshots. The output shape gives 41 snapshots, each a two-by-two matrix.

**What have we checked?** The hand calculations fix two early updates. Central differences check the NumPy formulas without using PyTorch. The two training histories compare the accumulation of many gradients across repeated rows. Finally, the library comparison shows how easily a different distance can change the objective.

None of these checks tells us whether a new mug will be found. We still need an experiment in which the design identities were kept out of training.

<!-- page -->

## 8. Common mistakes

### Teaching the wrong relationship

**Reversing the labels.** Some published pair losses use 0 to mean a match. Our convention uses 1. Before trusting code, check the case $D=0,m=2$. A match should cost zero and a nonmatch should cost $2^2/2=2$. If these results are reversed, inspect what the data loader means by its labels.

**Assuming every change to a photo preserves the answer.** A crop can remove an irrelevant table. It can also remove the only mark that distinguishes two designs. Inspect pairs after augmentation. Ask whether a human who sees only those two views could verify the intended relationship.

**Calling every other image a negative.** A catalog can have duplicate listings. Two photos drawn from different files may show the same product. Check identity information and review a sample of the closest negatives. If several candidates are genuinely acceptable, single-positive cross-entropy pushes down some correct answers.

**Letting the query find itself.** In a collection searched against itself, the diagonal distance in the comparison table is zero. Exclude the query’s own position. For a training positive, require a different view. For held-out retrieval, keep relevant gallery entries but avoid duplicating the exact query file.

### Measuring different quantities

**Using a squared margin with an ordinary norm.** A Euclidean distance of 3 becomes 9 after squaring. For pairs, comparing $D$ with $m$ is equivalent to comparing $S$ with $m^2$ for nonnegative distances. The penalties $[m-D]_+^2$ and $[m^2-S]_+^2$ still have different values and gradients. For triplets, even the difference of two squares depends on the sum of the distances.

**Mixing a score with a distance.** A larger cosine means a better match. A larger Euclidean distance means a worse match. If a nearly identical normalized candidate is ranked last, check which direction you sorted. On unit vectors $S=2-2s$ gives a quick cross-check.

**Normalizing only at evaluation.** The trained model may have used length as information. Changing to unit vectors can change which neighbor is first. In this example the training set even contains $(0,0)$, which cannot be normalized. The main gallery experiment uses raw embeddings. The separate candidate example uses only nonzero vectors.

<!-- page -->

### Trusting an uninformative gradient

**Initializing every weight to zero.** All photos coincide. A positive margin can produce a large cost while the weight derivatives vanish. Compare a few input rows and their embeddings. Monitor distances as well as losses. In a linear model with suitable dimensions, the identity matrix is one simple noncollapsed start.

**Relying on an average when almost every comparison is easy.** A batch with one informative negative among 999 easy ones may produce a small average cost. Report the fraction of comparisons with a nonzero penalty. Also check how frequently each design appears as an anchor. The largest classes can dominate the training signal.

**Forgetting a repeated position.** With a shared encoder a photo can receive contributions from both sides of a pair and all three triplet roles. Use an accumulation operation, then compare the full gradient to the result of adding a few individual terms manually.

**Checking a derivative exactly at a switch.** If the triplet violation is zero, a small positive weight perturbation can activate it and a negative perturbation can leave it inactive. Test the chosen convention directly. Move away from the switch for a central-difference check. In a model with negative mining, hold the selected rows fixed during the check.

### Evaluating the wrong task

**Splitting pairs instead of identities.** Forming all comparisons and randomly splitting the list can put the same photograph in training and evaluation. If the goal is to recognize new products, split by design first. Then generate the comparisons inside each split. The gallery and queries in an evaluation split should of course have some designs in common for a retrieval task.

**Choosing the model by comparing unrelated training losses.** The pair mean depends on the chosen positive and negative frequencies. The triplet mean depends on the required lead and the number of easy triplets. A smaller number across two different formulas need not indicate a better search engine. Evaluate both on the same queries.

**Deploying the training margin as a cutoff.** The pair margin says where a negative stops incurring training cost. A deployment cutoff answers whether a proposed result is trustworthy enough to return. Choose it using a validation set containing the kinds of matches and nonmatches expected in use.

> **One final diagnostic.** Keep a list of the nearest false matches. A high score on an average can coexist with a systematic error on one group of products. The individual mistakes often explain whether we need better features, better labels or a different acceptance rule.

<!-- page -->

## 9. Ten exercises

Use Euclidean distance $D$, squared distance $S=D^2$ and $[t]_+=\max(0,t)$. A matching pair has label $y=1$. For an anchor $a$, a positive $p$ and a negative $n$, use the chapter’s losses

$$
C=\frac y2 D^2+\frac{1-y}{2}[m-D]_+^2,
\qquad T=[S(a,p)-S(a,n)+\alpha]_+.
$$

The [full solutions](#solutions-to-the-ten-exercises) follow the mini project.

### Easy · Read a distance

**1. A change of scale.** Two images map to $u=(3,1)$ and $v=(6,5)$. With margin $m=6$, find $D$, $S$ and the pair loss for each possible label. A second program doubles every coordinate and doubles the margin. Which distances and losses change? Does the different-pair penalty still apply?

**2. Find a useful rival.** A search system assigns one coordinate to each item. The query sits at $a=3$ and its correct result at $p=1$. Five incorrect results sit at $4,5,5.5,6,7$. Use $\alpha=5$.

Calculate each triplet loss. Which incorrect result beats the correct one, and which ties it? Choose a rival strictly farther away than the correct result that still incurs a positive loss. How far from the anchor must a negative be for zero loss?

**3. The price of accepting a match.** A parcel scanner accepts a pair as the same parcel when $D\le h$. The validation distances are below.

| Verified relationship | Distances |
|:--|:--|
| Same parcel | 1, 3, 5 |
| Different parcels | 2, 4, 6 |

List all real thresholds $h\ge0$ that minimize the number of mistakes. Now charge three units for accepting a different parcel and one unit for rejecting a true match. Which thresholds minimize total cost? Does the training margin alone tell you which rule to deploy?

<!-- page -->

### Medium · Follow one update or one sampling decision

**4. A shared endpoint.** Three trainable scalar embeddings start at $u=1$, $v=5$ and $w=-1$. The pair $(u,v)$ matches. The pair $(u,w)$ differs. Use $m=4$ and average their pair losses.

Find the three partial derivatives of the mean. Take a simultaneous gradient descent step with learning rate $1/2$. Compute the new mean loss. Why is the sum $u+v+w$ unchanged? Explain why computing one pair update before taking the other pair’s derivative could change the result.

**5. A confident mistake.** A query has similarity scores $[\ln2,0,-\ln2]$. Only the middle candidate is correct. At positive temperature $\tau$, divide each score by $\tau$ and take softmax. The InfoNCE loss is the negative natural logarithm of the correct candidate’s probability.

For $\tau=1$ and $\tau=1/2$, calculate all three probabilities, the loss and its derivative with respect to the original middle score. Does cooling the distribution improve the rank of the correct result? What changes in the learning signal?

**6. Who gets to be the anchor?** A field guide has four species with $4,3,2,1$ photographs respectively. Two distinct photos match if they show the same species. Count unordered matching and different pairs. Count ordered triplets with three distinct photos by anchor species. How many use the lone photo as a negative?

The mean triplet losses for the first three anchor species are $1,2,5$ respectively. Compare the expected loss when drawing uniformly from all valid triplets with the loss when choosing an eligible anchor species uniformly first and then a valid triplet uniformly within it.

**7. A zero loss becomes positive.** A sketch has three binary features. A row $x$ maps to the scalar $xW$. The shared weight column $W$ starts with entries $1,2,-1$ in that order. Use $\alpha=2$ and average the two triplet losses.

| Triplet | Anchor features | Positive features | Negative features |
|:--|:--|:--|:--|
| A | $(1,1,0)$ | $(1,0,1)$ | $(0,1,0)$ |
| B | $(1,0,0)$ | $(0,1,1)$ | $(0,0,1)$ |

Compute the initial losses and the gradient of their mean with respect to $W$. Take one step of size $1/2$. Recompute both losses. How can a triplet that contributed zero gradient end up costing more?

<!-- page -->

### Hard · Decide what the objective rewards

**8. Conflicting rankings.** Two reviewers use the same query $a$ and two results $u,v$. One ranks $u$ first, giving the triplet $(a,u,v)$. The other ranks $v$ first, giving $(a,v,u)$. Both use margin $\alpha>0$. The embeddings can move freely.

Write the two losses using the gap $g=S(a,v)-S(a,u)$. Find the smallest possible average and every gap that attains it. Can putting all three embeddings at the same point be optimal?

Now give the first ranking three votes and the second one vote. Average the four losses. Find the optimal gap and the minimum. Construct a one-dimensional solution. Show that at complete collapse every embedding gradient vanishes even with these unequal votes.

**9. Three species on a circle.** Each species in a collection of three has two photos. All photos of species $i$ map to the same unit vector $u_i$ in the plane. Use one triplet for each ordered choice of two different species, with the positive from the anchor’s species and the negative from the other.

Find the largest squared margin $\alpha$ allowing zero loss on every triplet. What is the largest pair margin $m$ allowing zero loss on every pair? For any $\alpha>0$, find the smallest possible mean of the six triplet losses. Start by expanding $\|u_1+u_2+u_3\|^2$, the squared length of the vector sum. Exhibit coordinates attaining your bound.

**10. Two correct captions.** An image has three candidate captions. Both captions 1 and 2 are correct. Caption 3 is unrelated. For real scores $s_j$ let $q_j=e^{s_j}/\sum_{k=1}^3e^{s_k}$. A system trained to select caption 1 uses loss $A$. Two alternatives are $B$ and $C_{\rm avg}$.

$$
A=-\ln q_1,\qquad B=-\ln(q_1+q_2),\qquad
C_{\rm avg}=-\tfrac12(\ln q_1+\ln q_2).
$$

For scores $[\ln4,0,\ln2]$, evaluate all three losses. Derive their gradients with respect to the scores and compare the update to caption 2. Prove $C_{\rm avg}-B\ge\ln2$ and characterize equality. Which objective fits a report that a single selected caption was either 1 or 2? Which fits equally frequent individual selections of captions 1 and 2?

<!-- page -->

## 10. One-page summary and mini project

### The chapter on one page

**Decide what counts as a match.** An encoder $f_\theta$ maps a photo to an embedding. For two embeddings $u,v$, write $r=u-v$, $D=\lVert r\rVert_2$ and $S=D^2$. Distances are smaller for closer points. The hinge $[t]_+=\max(0,t)$ charges only a positive violation.

**Pairwise contrastive loss.** A match has $y=1$. Different pairs have $y=0$ and a requested minimum distance $m>0$.

$$
C=\frac y2D^2+\frac{1-y}{2}[m-D]_+^2.
$$

For a match, $\nabla_u C=r$. For a different pair with $0<D<m$, $\nabla_u C=(D-m)r/D$. At $D\ge m$ a different pair has zero gradient. In each case $\nabla_v C=-\nabla_u C$. A different pair at zero distance has no unique derivative. Check for collapse.

**Squared triplet loss.** Let $a,p,n$ denote the anchor, positive and negative. The requested lead $\alpha>0$ is in squared units.

$$
T=[S(a,p)-S(a,n)+\alpha]_+.
$$

When active, the three gradients in order are $2(n-p),2(p-a),2(a-n)$. Otherwise we use zero. Check that their sum is zero. Training can improve the lead without shrinking the positive distance. For a unit-vector pair with cosine $s$, $S=2-2s$.

**Candidate classification.** If $c$ is the only positive among candidates with similarities $s_j$, apply softmax to $s_j/\tau$ with temperature $\tau>0$. For probabilities $q_j$, the loss is $-\ln q_c$. The score derivative is $(q_j-\delta_{jc})/\tau$, where $\delta_{jc}=1$ for $j=c$ and zero otherwise.

**Share the encoder.** For $Z=XW$, sum contributions for every occurrence of each row. Divide by the number of comparisons once. With $G$ the resulting mean-loss derivatives for $Z$, the weight gradient is $X^\top G$.

> **A practical check.** Split by design before forming comparisons. Evaluate retrieval on a common gallery. Use validation data to choose a cutoff if some queries may have no match. A zero training loss alone says little about new designs.

<!-- page -->

### Mini project · Can the desk promise a replacement?

A shopper wants to order another mug of the same design. The desk can return a catalog entry or say the design is absent. You will compare the two trained encoders and the original features, then choose how cautious to be about accepting a result.

Everything runs in the same notebook as Section 7. Each input is a synthetic description of a photo in two numbers, design measurement and background measurement. A separate catalog identity tells us the right answer. We have deliberately added measurement variation to the first coordinate of the query photos.

### Plan the experiment before reading the results

The **training split** was used to adjust weights. Use a **validation split** to choose a model and a decision rule. Hold a separate **test split** for evaluating those frozen choices. Each gallery contains one photo per listed design. A query is another photo. Two query designs in each evaluation split are absent from its gallery.

| Split | Designs represented | Job |
|:--|:--|:--|
| Training | A, B, C | Fit two weight matrices |
| Validation | D through I | Pick a matrix and cutoff |
| Test | J through O | Score the locked system |

Here are the rules of this experiment.

1. Rank the four gallery entries by ordinary Euclidean distance between raw embeddings. At equal distances take the first entry in gallery order.
2. Compare three matrices in the order identity, trained pair, trained triplet. Choose the one with the largest top-1 accuracy on validation queries **whose designs are present**. In a tie keep the first matrix in that order.
3. For that matrix only, accept the nearest entry if its distance is at most $h$. Try $h=0.5,0.9,1.2$. Minimize the total number of wrong decisions on **all** validation queries. Break ties in favor of the smaller cutoff.
4. Evaluate the locked system on test queries. Report retrieval accuracy on present designs, the overall number of correct actions and a breakdown of the errors.

The two-stage selection reflects a desk that values finding the right item for known products first. With different costs it could make sense to select the model and threshold together. We specify the rule now so that the test outcomes cannot influence it.

<!-- page -->

### Mini project · Build a small search engine

Let $Q$ denote a matrix of query features and $R$ a matrix of gallery features. Form $QW$ and $RW$ with exactly the same weights. For each query $i$ and gallery row $j$, the squared separation is

$$
S_{ij}=\sum_l[(QW)_{il}-(RW)_{jl}]^2.
$$

Here $l$ runs over embedding coordinates. The smallest entry along a row gives the smallest distance. Take the square root only for the selected result because the cutoff is in ordinary distance units.

```python
def nearest(Q, R, W):
    q = np.asarray(Q, dtype=float) @ W
    r = np.asarray(R, dtype=float) @ W
    if q.ndim != 2 or r.ndim != 2 or min(q.shape+r.shape) == 0:
        raise ValueError("Need nonempty photo matrices")
    if not np.isfinite(q).all() or not np.isfinite(r).all():
        raise ValueError("Embeddings must be finite")
    diff = q[:, None, :] - r[None, :, :]
    sq = (diff*diff).sum(axis=2)
    best = sq.argmin(axis=1)
    distance = np.sqrt(sq[np.arange(len(q)), best])
    return best, distance

def decide(best, distance, h):
    if not np.isfinite(h) or h < 0:
        raise ValueError("Invalid cutoff")
    return np.where(distance <= h, best, -1)
```

For six queries, four references and two coordinates, `q[:, None, :]` has shape `(6, 1, 2)` and `r[None, :, :]` has shape `(1, 4, 2)`. The subtraction pairs every query with every gallery row, making shape `(6, 4, 2)`. Summing across the last axis leaves a six-by-four table.

A returned position of $-1$ means “absent.” Do not use that value to index a list of gallery names. Python would return the last gallery entry.

This direct construction is handy for a laptop exercise. A large catalog can store gallery embeddings once and process queries or gallery rows in smaller groups, keeping the nearest result found so far.

<!-- page -->

### Mini project · Select the encoder

Use gallery positions $0,1,2,3$ for D, E, F, G respectively. The gallery feature rows are $(3,0),(4,2),(5,0),(6,2)$. The first four query designs are present. H and I are outside this gallery.

| Query design | Query features | Correct position |
|:--|:--|--:|
| D | $(3.4,2)$ | 0 |
| E | $(4.1,0)$ | 1 |
| F | $(5.2,2)$ | 2 |
| G | $(5.7,0)$ | 3 |
| H | $(6.7,2)$ | $-1$ |
| I | $(2.5,0)$ | $-1$ |

```python
Rv = np.array([[3., 0.], [4., 2.], [5., 0.], [6., 2.]])
Qv = np.array([[3.4, 2.], [4.1, 0.], [5.2, 2.],
               [5.7, 0.], [6.7, 2.], [2.5, 0.]])
truth_v = np.array([0, 1, 2, 3, -1, -1])
present = truth_v >= 0
models = [("initial", W0), ("pair", pair_path[-1]),
          ("triplet", trip_path[-1])]
hits = []
for name, W in models:
    best, distance = nearest(Qv, Rv, W)
    right = (best[present] == truth_v[present]).sum()
    hits.append(right)
    print(name, best[present], right, "of", present.sum())
name, chosen = models[np.argmax(hits)]
assert name == "pair"
```

Expected output

```text
initial [1 2 3 2] 0 of 4
pair [0 1 2 3] 4 of 4
triplet [1 1 2 3] 3 of 4
```

The identity matrix lets the background dominate. The triplet model ranks three of the four correct designs first. The pair model ranks all four first and wins under the stated rule. It wins despite finishing with a positive training cost. The triplet model’s zero cost applied to a different list of comparisons.

The question now is why the triplet model missed D. Inspect the two nearest designs before choosing a cutoff.

<!-- page -->

### Mini project · Audit one query and set the cutoff

The D query is $(3.4,2)$. Its differences from D and E are $(0.4,2)$ and $(-0.6,0)$. For a diagonal weight matrix with entries $w,b$, those distances are

$$
D_{\rm D}=\sqrt{(0.4w)^2+(2b)^2},\qquad D_{\rm E}=0.6|w|.
$$

At the triplet result $w=65/48,b=1/3$, the distance to D is $\sqrt{(13/24)^2+(2/3)^2}=\sqrt{425}/24\approx0.8590$. The distance to E is $0.6(65/48)=0.8125$. The residual background influence makes E win. With the pair weights $w\approx1.994802,b\approx0.000393$, the respective distances are about 0.798 and 1.197. D now wins.

**Select the decision rule.** For each allowed cutoff, count every accepted wrong position and every incorrect rejection as one error. For an absent design a rejection is correct. The row order is still D through I.

```python
best_v, dv = nearest(Qv, Rv, chosen)
print(best_v)
print(dv.round(6))
grid = [0.5, 0.9, 1.2]
errors = []
for h in grid:
    decision = decide(best_v, dv, h)
    errors.append(int((decision != truth_v).sum()))
    print(h, decision, errors[-1])
cutoff = grid[np.argmin(errors)]
assert cutoff == 0.9
```

Expected output

```text
[0 1 2 3 3 0]
[0.797921 0.199482 0.398961 0.598441 1.396362 0.997401]
0.5 [-1  1  2 -1 -1 -1] 2
0.9 [ 0  1  2  3 -1 -1] 0
1.2 [ 0  1  2  3 -1  0] 1
```

At $h=0.5$ the correct proposals for D and G are rejected. At $h=1.2$ the unseen I query is accepted as D. At $h=0.9$ all four known queries are accepted correctly and both absent ones rejected. This gives zero validation errors.

**Lock the system.** Store the pair-trained matrix, raw distance rule and $h=0.9$. The validation results helped choose this combination. We still need an independent evaluation.

<!-- page -->

### Mini project · Open the test gallery

This gallery contains J, K, L, M in positions 0 through 3. N and O are new designs with no match. The positions are local to the new gallery. No fitting or selection is repeated.

```python
Rt = np.array([[7., 0.], [8., 2.], [9., 0.], [10., 2.]])
Qt = np.array([[7.2, 2.], [8.6, 0.], [8.85, 2.],
               [10.48, 0.], [7.65, 2.], [10.8, 0.]])
truth_t = np.array([0, 1, 2, 3, -1, -1])
best_t, dt = nearest(Qt, Rt, chosen)
actions = decide(best_t, dt, cutoff)
known = truth_t >= 0
print(best_t)
print(dt.round(6))
print(actions)
print("top-1", (best_t[known] == truth_t[known]).mean())
print("all decisions", (actions == truth_t).mean())
np.testing.assert_array_equal(actions, [0, 2, 2, -1, 1, -1])
```

Expected output

```text
[0 2 2 3 1 3]
[0.398961 0.797921 0.299221 0.957506 0.698181 1.595842]
[ 0  2  2 -1  1 -1]
top-1 0.75
all decisions 0.5
```

Read the system’s choices by name. Distances in this table are rounded **after** comparison with the cutoff.

| Query | Nearest | Distance | Action | Result |
|:--|:--|--:|:--|:--|
| J | J | 0.399 | J | Correct |
| K | L | 0.798 | L | Wrong design |
| L | L | 0.299 | L | Correct |
| M | M | 0.958 | Absent | Missed match |
| N | K | 0.698 | K | False acceptance |
| O | M | 1.596 | Absent | Correct |

Three of the four known designs were first in the ranking. That gives top-1 accuracy $3/4=75$ percent before rejection. The locked return-or-reject rule made three correct decisions among six queries, giving $3/6=50$ percent.

Those percentages use different denominators and ask different questions. Both belong in the report. A single accuracy value could conceal why a customer received a wrong item or no recommendation at all.

<!-- page -->

### Mini project · Which errors could a cutoff repair?

**The ranking error.** The K query is $(8.6,0)$. The true K reference is $(8,2)$ and the L reference is $(9,0)$. The feature gaps are $(0.6,-2)$ to K and $(-0.4,0)$ to L. After the encoder nearly removes background, the first coordinate favors L. Lowering the threshold could reject this recommendation. No cutoff can turn the second-place result into the first.

**The missed match.** M is correctly ranked at a distance of about 0.958. To accept it under a rule $D\le h$ we would need $h$ at least as large as this distance.

**The false acceptance.** N has no match, yet it lies only about 0.698 from K. To reject it we would need $h$ strictly below this distance.

Thus even if we were free to choose a different cutoff, we could not both accept M and reject N. In symbols we would need $D_{\rm M}\le h<D_{\rm N}$, which implies $D_{\rm M}<D_{\rm N}$. The observed order is the reverse. The difficulty is visible in the representation itself.

### A recommendation for the desk

> On the four test photos with a catalog match, search put the right design first three times. The final rule made three correct decisions on six requests, including two requests for designs outside the catalog. One wrong design ranked first and an unavailable design looked closer than a real match. I would show proposed matches to a reviewer before promising a replacement and collect more examples of look-alike patterns.

**Your deliverable.** Save the validation ranking table, the cutoff comparison, the six test decisions and a recommendation. Distinguish a failure of the ranking from a failure to reject an unknown design. Include the two distances that prove a single cutoff cannot fix both M and N.

**A follow-up experiment.** Propose a third feature that would distinguish patterns that have almost the same value on the first measurement. Decide how you would measure it without using the catalog answer. Keep any new designs for a fresh final test separate before training. This six-query result has already influenced the proposal.

The complete study used synthetic descriptors and a deliberately small gallery. Its value is that we can trace every choice from a label through a gradient to a customer-facing result. A real visual search system would require real image features and evaluation on a much larger independent collection.

<!-- page -->

## Solutions to the ten exercises

### 1. A change of scale

Subtract corresponding coordinates. The displacement from $u$ to $v$ is $(6-3,5-1)=(3,4)$. Hence $S=3^2+4^2=9+16=25$ and $D=\sqrt{25}=5$.

For $y=1$ the second term in $C$ vanishes. For $y=0$ the first vanishes. This gives

$$
C_{\rm match}=\frac{25}{2}=12.5,\qquad
C_{\rm different}=\frac{[6-5]_+^2}{2}=\frac{1^2}{2}=0.5.
$$

After doubling, the displacement is $(6,8)$. Now $S=36+64=100$, $D=10$ and $m=12$. The losses become $100/2=50$ and $[12-10]_+^2/2=2$ respectively. Both costs quadrupled. The different pair still falls short of its margin because $10<12$.

In general multiplying coordinates and margin by $c>0$ multiplies $D$ by $c$. It also gives $[cm-cD]_+=c[m-D]_+$ because the sign of the gap stays fixed. Squaring either quantity multiplies its contribution by $c^2$.

### 2. Find a useful rival

In one dimension the distance is the absolute difference. The correct result has distance $|3-1|=2$ and squared distance $2^2=4$. Each rival incurs

$$
T=[4-S(a,n)+5]_+=[9-S(a,n)]_+.
$$

| Rival $n$ | $D(a,n)$ | $S(a,n)$ | $9-S(a,n)$ | $T$ |
|--:|--:|--:|--:|--:|
| 4 | $4-3=1$ | 1 | 8 | 8 |
| 5 | $5-3=2$ | 4 | 5 | 5 |
| 5.5 | $5.5-3=2.5$ | 6.25 | 2.75 | 2.75 |
| 6 | $6-3=3$ | 9 | 0 | 0 |
| 7 | $7-3=4$ | 16 | $-7$ | 0 |

The rival at 4 is closer than the correct result. The rival at 5 ties it. Only 5.5 lies strictly farther away while still costing something. It already ranks behind the correct result, yet the gap in squared distances is only $6.25-4=2.25$.

Zero loss requires $9-S(a,n)\le0$, so $D(a,n)^2\ge9$. Distances are nonnegative. The smallest qualifying distance is $\sqrt9=3$.

<!-- page -->

### 3. The price of accepting a match

Two mistakes are possible. Let $F$ count different parcels accepted as matches and $R$ count true matches rejected. With equal costs we minimize $F+R$. With the new prices we minimize $3F+R$.

At $h=0$ all six distances exceed the threshold. The scanner rejects every pair, so $F=0$ and $R=3$. As $h$ rises past each recorded value, one decision changes. At equality the scanner already accepts the pair because the rule is $D\le h$.

- Reaching 1, 3 or 5 accepts one more true match and reduces $R$ by one.
- Reaching 2, 4 or 6 accepts one more different parcel and increases $F$ by one.

Between consecutive values no decision changes. This covers every nonnegative threshold.

| Range of $h$ | $F$ | $R$ | Mistakes $F+R$ | Cost $3F+R$ |
|:--|--:|--:|--:|--:|
| $0\le h<1$ | 0 | 3 | 3 | $0+3=3$ |
| $1\le h<2$ | 0 | 2 | 2 | $0+2=2$ |
| $2\le h<3$ | 1 | 2 | 3 | $3+2=5$ |
| $3\le h<4$ | 1 | 1 | 2 | $3+1=4$ |
| $4\le h<5$ | 2 | 1 | 3 | $6+1=7$ |
| $5\le h<6$ | 2 | 0 | 2 | $6+0=6$ |
| $6\le h$ | 3 | 0 | 3 | $9+0=9$ |

The minimum is two mistakes. Every threshold with $1\le h<2$, $3\le h<4$ or $5\le h<6$ achieves this. The smallest weighted cost is also two, achieved only for $1\le h<2$. The two errors in this range are both missed matches.

**Why the margin cannot decide.** The distance margin determines when the training penalty on a different pair reaches zero. The scanner’s threshold determines which parcels it accepts. These six distances stayed fixed while the costs changed which thresholds were best. Choose a threshold using validation cases and the consequences of the decisions. Check the chosen rule on fresh parcels.

<!-- page -->

### 4. A shared endpoint

Let $J$ be the average of the two losses. Initially the matching distance is $|1-5|=4$. The different pair has distance $|1-(-1)|=2<4$. Its penalty applies. The two costs are $4^2/2=8$ and $(4-2)^2/2=2$, giving $J=(8+2)/2=5$.

**Differentiate near the starting point.** We have $u>w$, so $|u-w|=u-w$ for sufficiently small changes. The gap $4-u+w$ remains positive nearby. The two factors of $1/2$, one in each loss and one for the mean, give

$$
J=\frac14\big[(u-v)^2+(4-u+w)^2\big].
$$

The derivative of a square of a function is twice the function times its derivative. The shared endpoint $u$ appears with opposite signs inside the two squares.

$$
\begin{aligned}
\frac{\partial J}{\partial u}
&=\frac{2(u-v)-2(4-u+w)}{4}=\frac{-8-4}{4}=-3,\\
\frac{\partial J}{\partial v}
&=\frac{-2(u-v)}{4}=\frac84=2,\\
\frac{\partial J}{\partial w}
&=\frac{2(4-u+w)}{4}=\frac44=1.
\end{aligned}
$$

**Move all three points.** Subtract half the derivative vector from the initial vector.

$$
[u',v',w']=[1,5,-1]-\tfrac12[-3,2,1]=[2.5,4,-1.5].
$$

The new distances are $|2.5-4|=1.5$ and $|2.5-(-1.5)|=4$. The different pair now meets the margin. The new mean is $(1.5^2/2+0)/2=2.25/4=0.5625$.

The sum stays at $1+5-1=5$ because $-3+2+1=0$. Each pair depends on a difference. Its two endpoint derivatives cancel when added.

**What if we move too early?** The matching term alone contributes $(u-v)/2=-2$ to the mean’s derivative at $u$. Applying its step first moves $u$ to $1-(-2)/2=2$. The second gap is now $4-2-1=1$. Its contribution to the derivative at $w$ would be $1/2$ in place of the original 1. That sequence of steps evaluates the derivatives at different points.

<!-- page -->

### 5. A confident mistake

Let $s_j$ be the original score at position $j$, numbered 1 through 3. Write $q_j$ for its softmax probability at the chosen temperature. Position 2 is correct.

**Temperature 1.** The exponential weights are $e^{\ln2}=2$, $e^0=1$ and $e^{-\ln2}=1/2$. They sum to $2+1+1/2=7/2$. Divide each by that sum.

$$
q=[4/7,2/7,1/7],\qquad -\ln q_2=\ln(7/2)\approx1.252763.
$$

**Temperature $1/2$.** Dividing the scores by $1/2$ doubles them. Each exponential is squared since $e^{2s}=(e^s)^2$. The weights become $4,1,1/4$, with sum $4+1+1/4=21/4$. Thus

$$
q=[16/21,4/21,1/21],\qquad -\ln q_2=\ln(21/4)\approx1.658228.
$$

**Derivative with respect to the original score.** Let $Z=\sum_{j=1}^3 e^{s_j/\tau}$ be the shared denominator and write $J$ for the loss. Separate the logarithm of the quotient. Only the middle term of $Z$ depends on $s_2$.

$$
\begin{aligned}
J&=-\ln\frac{e^{s_2/\tau}}{Z}=\ln Z-s_2/\tau,\\
\frac{\partial Z}{\partial s_2}&=e^{s_2/\tau}\frac1\tau,\\
\frac{\partial J}{\partial s_2}
&=\frac{1}{Z}\frac{e^{s_2/\tau}}{\tau}-\frac1\tau
=\frac{q_2-1}{\tau}.
\end{aligned}
$$

At temperature 1 the derivative is $2/7-1=-5/7$. At temperature $1/2$ it is $(4/21-1)/(1/2)=2(-17/21)=-34/21$.

A positive temperature keeps the score order fixed, so the correct result stays second. Cooling puts more probability on the wrong leader. The correct result’s probability falls from $2/7=6/21$ to $4/21$. Its loss increases. The derivative becomes more negative, so the same descent rate would raise the middle score more if it could be adjusted directly.

<!-- page -->

### 6. Who gets to be the anchor?

There are $4+3+2+1=10$ photos. Choosing a first and second photo gives $10\cdot9$ ordered choices. Each unordered pair appears in both orders, so there are $90/2=45$ pairs.

For a species with $c$ photos there are $c(c-1)/2$ unordered matches by the same argument. The total is

$$
\frac{4\cdot3}{2}+\frac{3\cdot2}{2}+\frac{2\cdot1}{2}
+\frac{1\cdot0}{2}=6+3+1+0=10.
$$

The other $45-10=35$ pairs show different species.

**Count triplets.** The anchor and positive have distinct roles. There are $c$ anchor choices, $c-1$ other photos of the same species and $10-c$ photos outside it. Multiply without dividing by two.

| Species | Ordered anchor and positive choices | Negative choices | Triplets |
|:--|--:|--:|--:|
| First | $4\cdot3=12$ | $10-4=6$ | $12\cdot6=72$ |
| Second | $3\cdot2=6$ | $10-3=7$ | $6\cdot7=42$ |
| Third | $2\cdot1=2$ | $10-2=8$ | $2\cdot8=16$ |
| Fourth | $1\cdot0=0$ | $10-1=9$ | $0\cdot9=0$ |

There are $72+42+16=130$ triplets. The lone photo can never be an anchor or a positive. For every ordered match from the first three species it is one possible negative. Thus $12+6+2=20$ triplets use it.

**Compare the averages.** A uniform draw gives every triplet probability $1/130$. Multiplying each species’ mean by its number of triplets recovers that group’s total loss. Hence the expected loss is

$$
\frac{72(1)+42(2)+16(5)}{130}
=\frac{72+84+80}{130}=\frac{236}{130}\approx1.815385.
$$

Choosing an eligible species first gives each of the first three species probability $1/3$. The expected loss becomes $(1+2+5)/3=8/3\approx2.666667$. The third species receives weight $1/3$ in place of $16/130$. Its high loss therefore matters more. The scores themselves have stayed fixed.

<!-- page -->

### 7. A zero loss becomes positive

$W$ is a $3\times1$ column. Each row selects the weights at its ones and sums them. Use $a,p,n$ for the three scalar outputs within a triplet and $H=(a-p)^2-(a-n)^2+2$ for the quantity inside the positive part. Then $T=[H]_+$.

| Triplet | $a$ | $p$ | $n$ | $H$ | $T$ |
|:--|--:|--:|--:|:--|--:|
| A | $1+2=3$ | $1-1=0$ | 2 | $3^2-1^2+2=10$ | 10 |
| B | 1 | $2-1=1$ | $-1$ | $0^2-2^2+2=-2$ | 0 |

The mean is $J=(10+0)/2=5$. Triplet B has negative $H$, so its loss stays zero for small changes to $W$. For A the derivative of $T$ equals that of $H$. Differentiate both squares using the chain rule.

$$
\begin{aligned}
\frac{\partial T_A}{\partial a}&=2(a-p)-2(a-n)=6-2=4,\\
\frac{\partial T_A}{\partial p}&=-2(a-p)=-6,\\
\frac{\partial T_A}{\partial n}&=2(a-n)=2.
\end{aligned}
$$

For $xW=x_1W_1+x_2W_2+x_3W_3$ the derivative with respect to weight $W_j$ is $x_j$. Multiply each scalar derivative by its feature column, add the three contributions and divide by two for the mean.

$$
\begin{aligned}
\nabla_W J
&=\frac12\left(4\begin{bmatrix}1\\1\\0\end{bmatrix}
-6\begin{bmatrix}1\\0\\1\end{bmatrix}
+2\begin{bmatrix}0\\1\\0\end{bmatrix}\right)
=\frac12\begin{bmatrix}-2\\6\\-6\end{bmatrix}
=\begin{bmatrix}-1\\3\\-3\end{bmatrix},\\
W'&=\begin{bmatrix}1\\2\\-1\end{bmatrix}
-\frac12\begin{bmatrix}-1\\3\\-3\end{bmatrix}
=\begin{bmatrix}1.5\\0.5\\0.5\end{bmatrix}.
\end{aligned}
$$

A now gives $(1.5+0.5,1.5+0.5,0.5)=(2,2,0.5)$. Its loss is $[0^2-1.5^2+2]_+=[-0.25]_+=0$. B gives $(1.5,0.5+0.5,0.5)=(1.5,1,0.5)$. Its loss is $[0.5^2-1^2+2]_+=1.25$.

The new mean is $(0+1.25)/2=0.625$. Triplet B contributed zero to this step, yet the change to shared weights moved its three outputs. Its negative is now only one unit from the anchor. It will contribute to the next gradient.

<!-- page -->

### 8. Conflicting rankings

A positive gap $g=S(a,v)-S(a,u)$ means $u$ is closer. By substituting $-g$ and $g$ for the two differences in the triplet formula, the reviewers’ losses are

$$
T_1=[\alpha-g]_+,\qquad T_2=[\alpha+g]_+.
$$

Each positive part keeps its input when that input is positive and gives zero otherwise. The signs can change only at $g=-\alpha$ and $g=\alpha$.

| Gap | $T_1$ | $T_2$ | Equal-vote mean |
|:--|--:|--:|--:|
| $g<-\alpha$ | $\alpha-g$ | 0 | $(\alpha-g)/2$ |
| $-\alpha\le g\le\alpha$ | $\alpha-g$ | $\alpha+g$ | $2\alpha/2=\alpha$ |
| $g>\alpha$ | 0 | $\alpha+g$ | $(\alpha+g)/2$ |

In the first range $-g>\alpha$ and in the last $g>\alpha$. Both give a mean greater than $\alpha$. Thus every gap between $-\alpha$ and $\alpha$, including both endpoints, attains the minimum $\alpha$. Every gap is realizable. Set $a=0$. For $g\ge0$ take $u=0,v=\sqrt g$. For $g<0$ take $u=\sqrt{-g},v=0$. Collapse gives $g=0$, which is optimal here.

**Three votes to one.** The new mean is $J=(3T_1+T_2)/4$. Substitute the same three rows.

$$
J(g)=
\begin{cases}
3(\alpha-g)/4 & g<-\alpha,\\
[3(\alpha-g)+\alpha+g]/4=\alpha-g/2 & -\alpha\le g\le\alpha,\\
(\alpha+g)/4 & g>\alpha.
\end{cases}
$$

The three slopes are $-3/4,-1/2,1/4$. The formulas agree at each join. The cost decreases up to $g=\alpha$ and then increases. Its minimum is $\alpha-\alpha/2=\alpha/2$, achieved at $a=u=0,v=\sqrt\alpha$.

**Check collapse again.** At $a=u=v$, both losses are $\alpha>0$ and $J=\alpha-g/2$ nearby. The gradients of $g$ are

$$
\nabla_a g=2(a-v)-2(a-u),\quad
\nabla_u g=2(a-u),\quad \nabla_v g=2(v-a).
$$

All differences vanish. Multiplying these gradients by $-1/2$ gives zero for every gradient of $J$, even though the cost $\alpha$ is twice the best possible value.

To see a way out, start at zero and move only $v$ to a small real number $t$ with $0<t^2<\alpha$. Now $g=t^2-0=t^2$. The new cost $\alpha-t^2/2$ is smaller for every such move. A zero gradient can hide this improvement because the derivative of $t^2$ at zero is zero.

<!-- page -->

### 9. Three species on a circle

Each positive shares its anchor’s coordinates, so $S(a,p)=0$. Write $S_{ij}=S(u_i,u_j)$ for the squared distance between two species. The triplet loss becomes $[\alpha-S_{ij}]_+$. To make all six losses zero, every separation must satisfy $S_{ij}\ge\alpha$ for $i\ne j$.

**Bound the separations.** Write $u_i\cdot u_j$ for the dot product. Each vector has squared length $u_i\cdot u_i=1$. Put $P=u_1\cdot u_2+u_1\cdot u_3+u_2\cdot u_3$. Expanding the dot product of the sum with itself includes each distinct pair twice.

$$
\begin{aligned}
\|u_1+u_2+u_3\|^2&=1+1+1+2P=3+2P,\\
S_{ij}&=(u_i-u_j)\cdot(u_i-u_j)=2-2u_i\cdot u_j,\\
S_{12}+S_{13}+S_{23}&=6-2P=9-\|u_1+u_2+u_3\|^2\le9.
\end{aligned}
$$

A squared length is nonnegative. The three distances squared therefore average at most $9/3=3$. At least one must be at most 3, so $\alpha\le3$ is necessary.

**Attain the bound.** Choose the three points

$$
u_1=(1,0),\qquad
u_2=(-1/2,\sqrt3/2),\qquad
u_3=(-1/2,-\sqrt3/2).
$$

The last two have squared length $1/4+3/4=1$. For each of them the squared distance to $u_1$ is $(3/2)^2+(\sqrt3/2)^2=9/4+3/4=3$. Between them it is $0^2+(\sqrt3)^2=3$. The largest triplet margin is exactly 3. Matching pairs already coincide. Different pairs need $D\ge m$, so the largest pair margin is $\sqrt3$.

**What if the triplet margin is larger?** Write $\bar S$ for the mean squared distance across the six ordered choices. Each of the three values appears twice, giving $\bar S\le3$. Since $[t]_+\ge t$, the mean triplet loss satisfies

$$
\bar T\ge\frac16\sum_{i\ne j}(\alpha-S_{ij})
=\alpha-\bar S\ge\alpha-3.
$$

Also $\bar T\ge0$. Together these bounds give $\bar T\ge[\alpha-3]_+$. The three points above give this very loss on every triplet, proving it is the smallest possible mean for every $\alpha>0$.

<!-- page -->

### 10. Two correct captions

Exponentiating gives $[4,1,2]$. The sum is $4+1+2=7$, so $q=[4/7,1/7,2/7]$. The correct captions together have probability $4/7+1/7=5/7$. The costs are

$$
\begin{aligned}
A&=-\ln(4/7)=\ln(7/4)\approx0.559616,\\
B&=-\ln(5/7)=\ln(7/5)\approx0.336472,\\
C_{\rm avg}&=-\tfrac12[\ln(4/7)+\ln(1/7)]\\
&=-\tfrac12\ln(4/49)=\ln(7/2)\approx1.252763.
\end{aligned}
$$

**Separate the shared denominator.** Let $Z=e^{s_1}+e^{s_2}+e^{s_3}$ and $U=e^{s_1}+e^{s_2}$. The logarithm of each probability is $\ln q_j=s_j-\ln Z$. Also $q_1+q_2=U/Z$. Substitution gives

$$
\begin{aligned}
A&=\ln Z-s_1,\\
B&=\ln Z-\ln U,\\
C_{\rm avg}&=-\tfrac12(s_1-\ln Z+s_2-\ln Z)
=\ln Z-(s_1+s_2)/2.
\end{aligned}
$$

Collect score derivatives in order $1,2,3$. Each exponential differentiates to itself. The logarithm divides each derivative by the original sum. Since $s_3$ is absent from $U$, its derivative there is zero.

$$
\begin{aligned}
\nabla\ln Z&=\frac1Z[e^{s_1},e^{s_2},e^{s_3}]=q,\\
\nabla\ln U&=\frac1U[e^{s_1},e^{s_2},0]=[4/5,1/5,0].
\end{aligned}
$$

The gradient of $s_1$ is $[1,0,0]$ and that of $(s_1+s_2)/2$ is $[1/2,1/2,0]$. Subtract each corresponding vector.

$$
\begin{aligned}
\nabla A&=[4/7-1,1/7,2/7]=[-3/7,1/7,2/7],\\
\nabla B&=[4/7-4/5,1/7-1/5,2/7]\\
&=[(20-28)/35,(5-7)/35,2/7]=[-8/35,-2/35,2/7],\\
\nabla C_{\rm avg}&=[4/7-1/2,1/7-1/2,2/7]\\
&=[(8-7)/14,(2-7)/14,2/7]=[1/14,-5/14,2/7].
\end{aligned}
$$

**Check the signs and sums.** All three losses put derivative $2/7$ on the unrelated caption. Their gradient entries sum to zero because the three probabilities sum to one and each subtracted vector also sums to one. This agrees with the fact that adding a common constant to all scores leaves softmax unchanged.

<!-- page -->

### 10 continued · What happens to the second caption?

For direct gradient descent on the scores with positive learning rate $\eta$, multiply the middle derivative by $-\eta$. This gives the change to the second caption’s score.

| Objective | Change to $s_2$ | Effect |
|:--|--:|:--|
| $A$ | $-\eta/7$ | Lowers a correct caption |
| $B$ | $2\eta/35$ | Raises both correct captions |
| $C_{\rm avg}$ | $5\eta/14$ | Raises the second and lowers the first |

In $A$, the first caption is the only designated positive. Increasing the second score takes probability away from it. In $B$, either correct caption helps explain the event. In $C_{\rm avg}$, the two captions receive equal weight. Here caption 1 already has probability $4/7>1/2$, while caption 2 has only $1/7$.

**Prove the gap.** Both $q_1$ and $q_2$ are positive for finite scores. Combine the logarithms and use $\tfrac12\ln x=\ln\sqrt x$ for positive $x$.

$$
\begin{aligned}
C_{\rm avg}-B
&=\ln(q_1+q_2)-\tfrac12(\ln q_1+\ln q_2)\\
&=\ln(q_1+q_2)-\ln\sqrt{q_1q_2}\\
&=\ln\left(\frac{q_1+q_2}{\sqrt{q_1q_2}}\right).
\end{aligned}
$$

A square is nonnegative. Expand the square of the difference of the two square roots.

$$
\begin{aligned}
0&\le(\sqrt{q_1}-\sqrt{q_2})^2=q_1+q_2-2\sqrt{q_1q_2},\\
q_1+q_2&\ge2\sqrt{q_1q_2},\qquad
\frac{q_1+q_2}{\sqrt{q_1q_2}}\ge2.
\end{aligned}
$$

The logarithm is increasing, so $C_{\rm avg}-B\ge\ln2$. Equality holds exactly when the square vanishes, meaning $q_1=q_2$. The probabilities share a denominator and the exponential is strictly increasing, so this is equivalent to $s_1=s_2$.

**Choose from the observation.** If a single selection is known only to belong to the set $\{1,2\}$, its event probability is $q_1+q_2$. Use $B$. If half the recorded selections are 1 and the other half are 2, averaging their individual negative log probabilities gives $C_{\rm avg}$. It also penalizes an uneven split between the two valid captions.

> **Bridge to Chapter 11.** The encoder in this chapter could stretch and mix its inputs. What if a pattern depends on a combination of features that no single linear rule can detect? Chapter 11 starts with a perceptron, a unit that makes a decision from a weighted sum, and shows how several such units together can solve a problem one unit cannot.
