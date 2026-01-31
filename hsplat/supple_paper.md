# Gaussian Wave Splatting for Computer-Generated Holography-Supplementary Material

SUYEON CHOI*, Stanford University, USA

BRIAN CHAO*, Stanford University, USA

JACQUELINE YANG, Stanford University, USA

MANU GOPAKUMAR, Stanford University, USA

GORDON WETZSTEIN, Stanford University, USA

<!-- world view ray space space space Model View Projective Hologram transform Transform mapping transform canonical shifted space object hologram space hologram space y space y Scaling Rotation Translation xc x uϵ(xc) u(x) -->
![](https://web-api.textin.com/ocr_image/external/f33bf7d212143f63.jpg)

Fig. S1. **The** **Holographics** **pipeline.** We devise a graphics pipeline tailored for primitive-based CGH, dubbed the holographics pipeline. This pipeline takes in a set of optimized primitives from off-the-shelf neural rendering frameworks as input and converts them into primitives suitable for CGH calculation through a sequence of coordinate transformations. Our Gaussian Wave Splatting algorithms then use the transformed primitives as input tocompute the complex-valued wavefront of the hologram.

This document serves as supplementary material to the paper “Gaussian Wave Splatting for Computer-Generated Holography". The sections of this supplementary material are organized as follows.

In Section S1, we elaborate on the transformations of between various spaces, starting from the space where the collection of optimized Gaussians reside, to the space where the SLM is defined. We then explain in detail how Gaussian Wave Splatting takes into account all the aforementioned transformation parameters and splats a single Gaussian onto the SLM plane.

In Section S2, we describe in detail how to splat a collection of Gaussians using different occlusion-handling techniques to generated a hologram.We also elaborate on the optimization of 2DGS and 2DGS-OIT models used for GWS.

In Section S3, we describe the experimental holographic display setup and its corresponding calibration process we used to validate our algorithm.

In Section S4, we provide extensive simulated experiments to validate our method, including extended quantitative and qualitative baseline com-parisons, runtime analysis, additional discussion on view-dependent effects, and occlusion-handling techniques.

In Section S5, we show an extensive set of experimentally captured results.

In Section S6, we provide additional details of prior methods, including tilted plane propagation and deriving spectrums of triangles in polygon-based CGH.

'denotes equal contribution.

Authors' Contact Information: Suyeon Choi, suyeon@stanford.edu,Stanford University, USA; Brian Chao, brianchc@stanford.edu, Stanford University,USA; Jacqueline Yang, jyang01@stanford.edu, Stanford University, USA; Manu Gopakumar, manugopa@ stanford.edu, Stanford University, USA; Gordon Wetzstein,gordon.wetzstein@stanford. edu, Stanford University, USA.

## S1 Holographics Pipeline

Here, we outline our pipeline of primitive transformations, dubbed the holographics pipeline (Fig. S1). Just like the traditional graphics pipeline, we transform geometric primitives between various spaces in holographics, and we describe in detail these conversions in this section.

### S1.1 Geometric pipeline

We elaborate on the coordinate systems and transformations be-tween various spaces in holographicssuch that our framework is compatible with the traditional computer graphics pipeline [5,10]. While we primarily define these transformations for Gaussian primi-tives, it can easily be extended to other primitive-based CGHs [7,22].

**Model transform.** To begin with, we assume the optimized Gaus-sians from an off-the-shelf neural rendering framework [32,33] are defined by a full 3D covariance matrixΣw∈R3×3in world space centered at a pointμw∈R3×1:

$$\mathcal {G}\left(\mathbf {x}_{w}\right)=e^{-\frac {1}{2}\left(\mathbf {x}_{w}-\boldsymbol {μ}_{w}\right)^{\top }Σ_{w}^{-1}\left(\mathbf {x}_{w}-\boldsymbol {μ}_{w}\right)}\tag{S1}$$

The covariance matrix can be factorized into a scaling matrixSw∈R3×3and a rotation matrixRw∈R3×3sΣw=RwSwSwTRwT∈R3×3. These Gaussians in world space are transformed from the canonical space where we have a standard Gaussian centered at the origin as Eqs. S2 and S3 (see Fig. S1).

<!-- 111:2·Choi,Chao et al. -->

$$\mathcal {G}\left(\mathbf {x}_{c}\right)=e^{-\frac {1}{2}\mathbf {x}_{c}^{\top }\mathbf {x}_{c}}\tag{S2}$$

$$\mathbf {x}_{w}=R_{w}S_{w}\mathbf {x}_{c}+\boldsymbol {μ}_{w},\tag{S3}$$

$$\mathbf {x}_{c},\mathbf {x}_{w}\in \mathbb {R}^{3\times 1},$$

wherexcandxwdenote the coordinates in canonical space and world space, respectively. This can be thought as model transform.

**View transform and projective mapping.** To render these Gaussians in world space from a specific camera viewpoint,we apply a view transformationW∈R3x3that transforms Gaussians from world space into view space,where the camera is assumed to be looking into the negative z direction. This is followed by a projective transform defined by camera intrinsics (focal length, prin-cipal point, and projection type such as orthographic, perspective, fisheye, etc.) that converts the view space into the ray space, where the z-axis is parallel to the outgoing rays from all camera pixels. While this projective transform from view space to ray space is not affine, Zwicker et al. [38] introduced a local affine approximation of this mapping, allowing the covariance matrixΣ∈R2×2and the center of the Gaussianμ∈R2×1in ray space to be obtained by [14,38]:

$$Σ_{r}=JWΣ_{w}W^{\top }J^{\top },\tag{S4}$$

$$\boldsymbol {μ}_{r}=\mathbf {m}\left(W\boldsymbol {μ}_{w}\right),\tag{S5}$$

whereJ∈R2×3is the Jacobian of the affine approximation of the projective transformation m [38].

Finally, we make a minor modification to the aforementioned projective transform by "lifting" the projected 2D covariance and center back to 3D. This is necessary because the depth values are required for CGH calculation. Specifically,we augment μr with the the depth value of the Gaussian in view space and redefine it as:

$$\boldsymbol {μ}_{r}=\left[\begin{array}{c}\mathbf {m}\left(W\boldsymbol {μ}_{w}\right)\\ \left(W\boldsymbol {μ}_{w}\right)_{2}\end{array}\right]\tag{S6}$$

To lift 2D covariance back to 3D, we perform Eigenvalue decompo-sition on the projected 2D covariance matrix to get the 2D rotation and scalesRr′∈R2×2andSr′∈R2×2:

$$JWΣ_{w}W^{\top }J^{\top }=R_{r}^{\prime }S_{r}^{\prime 2}R_{r}^{\prime \top }\tag{S7}$$

Then, we augment the 2D rotation matrixRr′with zero rotation around the x and y axes and set the z-scale of the Gaussian to be zero:

$$R_{r}=\left[\begin{array}{cc}R_{r}^{\prime }&\mathbf {0}\\ \mathbf {0}&1\end{array}\right]\tag{S8}$$

$$S_{r}=\left[\begin{array}{c}S_{r}^{\prime }\\ 0\end{array}\right]\tag{S9}$$

and finally acquire the lifted 3D covarianceΣr∈R3×3:

$$Σ_{r}=R_{r}S_{r}S_{r}^{\top }R_{r}^{\top }\tag{S10}$$

Note that ray space coordinates xr also can be obtained from the world coordinate using the same transformation as in Eq. S5:

$$\mathbf {x}_{r}=\mathbf {m}\left(W\mathbf {x}_{w}\right)\tag{S11}$$

**Hologram** **transform.** To convert Gaussians in ray space to holo-grams, we must transform them into the hologram space, which is determined by the geometry of the optical parameters of the holographic display. For example, we can remap the z-values of Gaussians in ray space to the desired depth range determined by the focal length of the eyepiece. We set the origin of the hologram coordinate system at the center of the SLM and align the xy-plane with the SLM plane. In other words, the SLM is positioned atz=0plane. We refer to the transform from ray space to hologram space as hologram transform. The covariance matrix Σ and the center μ,coordinate vector x in hologram space are given by a corresponding 3D affine transformation matrix between these spacesT→h:

$$Σ=T_{r\rightarrow h}Σ_{r}T_{r\rightarrow h}^{\mathrm {T}},\tag{S12}$$

$$\boldsymbol {μ}=T_{r\rightarrow h}\boldsymbol {μ}_{r},\mathbf {x}=T_{r\rightarrow h}\mathbf {x}_{r}\tag{S13}$$

**Unified** **transformation.** By combining these transformations as described in Fig. S1, the entire process from canonical space to hologram space results in the covariance matrix Σand the transla-tion vectorμ in hologram space as follows:

$$Σ=\left(T_{r\rightarrow h}JWR_{w}S_{w}\right)S_{w}^{\top }R_{w}^{\top }W^{\top }J^{\top }T_{r\rightarrow h}^{\top }\tag{S14}\quad =TT^{\mathrm {T}}=RSS^{\mathrm {T}}R^{\mathrm {T}},\tag{S15}\tag{S16}$$

$$\boldsymbol {μ}=T_{r\rightarrow h}\mathbf {m}\left(W\boldsymbol {μ}_{w}\right),\tag{S17}$$

where S and R are the scaling matrix and the rotation matrix that defines the covariance matrix Σ.

In summary, the geometric pipeline in holographics starts with the parameters of an optimized Gaussian in world space, which are the covariance matrixΣwand the mean of the GaussianμwThese parameters are used to establish a geometric relationship between the hologram space and the canonical space. The parametersJ and W are determined by the camera intrinsics and extrinsics,while the optical configurations of the holographic display specifiesTr→h Using these parameters (R,S,μ) in Eqs. S14-S17, we derive the angular spectrum of each Gaussian in the hologram space in the next section.

### S1.2 Hologram pipeline

To perform wave splatting in hologram space from a collection of optimized Gaussians in world space, we derive a closed-form solution for the Gaussian wavefront in hologram space, enabling efficient parallel implementation. The key insight of our approachis that a simple closed-form solution exists in canonical space,which we leverage by mapping the plane wave (angular spectrum) in holo-gram space from its counterpart in canonical space. To this end, we first establish the geometric relationship within this pipeline (between these spaces) and derive the closed-form solution of the angular spectrum in the Fourier domain, $\hat {u}(\mathbf {k})$ , in hologram space. In other words, we map the spatial frequency component (i.e.,the value of $\hat {u}(\mathbf {k}))$  through a geometrical transformnation (translation, rotation, and scaling) from hologram space back to canonical space, focusing on each parameter R, S, and μ, obtained in the previous section. In the following, we present the local 3D affine transform

ACM Trans. Graph., Vol. 44, No. 4, Article 111. Publication date: August 2025.

<!-- Gaussian Wave Splatting for Computer-Generated Holography-Supplementary Material ·111:3 -->

obtained in the previous section, and the closed-form solution of the angular spectrum in canonical space, which is a simple Gaussian:

$$\mathbf {x}=RS\mathbf {x}_{c}+\boldsymbol {μ}\leftrightarrow \mathbf {x}_{c}=S^{-1}R^{-1}(\mathbf {x}-\boldsymbol {μ})\tag{S18}$$

$$\mathcal {G}\left(\mathbf {x}_{c}\right)=e^{-\frac {1}{2}\mathbf {x}_{c}^{\top }\mathbf {x}_{c}}\stackrel {\mathcal {F}}{longleftrightarrow}\hat {\mathcal {G}}_{c}\left(\mathbf {k}_{c}\right)=2\pi e^{-2\pi ^{2}\mathbf {k}_{c}^{\top }\mathbf {k}_{c}}\tag{S19}$$

wherexc and kc are the spatial coordinate and the wave vector in canonical space and $\hat {\mathcal {G}}$ denotes the Fourier transform ofG.

**Translation:**xt=x-μ. First, we translate the coordinate system by μ, aligning the orientation of the coordinate system with that of the Gaussian. Translation in the spatial domain is equivalent to applying a phase ramp in the Fourier domain:

$$\mathbf {x}_{t}=\mathbf {x}-\boldsymbol {μ}\leftrightarrow \hat {u}(\mathbf {k})=\hat {u}_{t}\left(\mathbf {k}_{t}\right)e^{j\mathbf {k}·\mathbf {x}}\tag{S20}$$

where the subscript t denotes the coordinnate after the translation.

**Rotation:**xo=R-1xt. Next, we map the angular spectrum at thext-ytplane to that in the object space, where our Gaussian lies on axo-yoplane. Geometrically, this local space can be obtained by rotating shifted hologram space,xtin the Euler angle order of x,y,and z,such that R-1=Rz-1R-1Rx-1and the coordinates are governed by the given rotation matrixxo=R-1xt.Since the wave vectors also follow the same rotational transformation, the plane wave corresponding to the wave vector kt corresponds to the plane wave corresponding tok=R-1ktin the object space.Thus,we can nonlinearly map the angular spectrum from the object space to the shifted hologram space as:

$$\mathbf {x}_{o}=R^{-1}\mathbf {x}_{t}\leftrightarrow \hat {u}_{t}\left(\mathbf {k}_{t}\right)=\text {det}(\mathbf {J})\hat {u}_{o}\left(R^{-1}\mathbf {k}\right)\tag{S21}$$

where $\text {det}(\mathbf {J})=\frac {k_{oz}}{k_{tz}}$ is the Jacobian determinant of the transforma-tion of Fourier coordinates. Note that this is essentially the cele-brated result of tilted wave propagation [22].

**Scaling:**xc=S-1xo. The final step to arrive at the canonical space is to scale the Gaussian accordingly. This is a simple 2D affine transformation without bias though, and we describe the full for-mulation, including the bias term b, which is zero in our case, for flexibility and completeness.

$$\mathbf {x}_{c}=S^{-1}\mathbf {x}_{o}+\mathbf {b}\tag{S22}$$

Using the affine theorem for two-dimensional Fourier transforms [6], we obtain

$$u_{o}\left(\mathbf {x}_{o}\right)=\mathcal {G}\left(S^{-1}\mathbf {x}_{o}+\mathbf {b}\right)\stackrel {\mathcal {F}}{\leftrightarrow }\hat {u}_{o}\left(\mathbf {k}_{o}\right)=\frac {1}{\text {det}S^{-1}}\hat {\mathcal {G}}_{c}\left(S^{\mathrm {T}}\mathbf {k}_{0}\right)e^{j\mathbf {b}^{\top }S^{\top }\mathbf {k}_{o}}$$

(S23)

where k is the wave vector and $\hat {u}_{o}$  and $\hat {\mathcal {G}}$  denotes the Fourier transform of uo and G, respectively

Combining Eqs. S20, S21, and S23, we obtain the final closed-form solution in hologram space presented in the manuscript, from the angular spectrum derived in canonical space:

$$\hat {u}(\mathbf {k})=\text {det}(\mathbf {J})\text {det}(S)\hat {\mathcal {G}}\left(SR^{-1}\mathbf {k}\right)e^{j\mathbf {k}·μ}.\tag{S24}$$

Note that while we setb=0in this formulation, this becomes ill-posed with the translation d we performed(d=μin Eq. S20) We can set the amount of displacement d arbitrarily, not limited to μ. For instance, we can useb=-S-1R-1μxyand=Cμzwhere μxyrepresents the transverse components of the vector μ, and μz represents the zcomponent ofμ, retaining its vector form. We show that how this formulation is compatible with the polygon-based methods in Section S6.

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 111. Publication date: August 2025. -->

<!-- 111:4 · Choi, Chao et al. -->

## S2 Additional Details on Software

In this section, we provide pseudocodes of the various algorithms described in the paper. In fact, all algorithms presented in the paper can be classified into three classes based on how occlusion is handled for primitives:

**·Naïve Wave Splatting (WS) Algorithm:** simply adding up the wavefront contribution of each primitive without any occlusion handling. Baselines that fall into this category in-clude: Naïve (sparse point cloud), Naïve (dense point cloud, RGBD), and our fast Gaussian Wave Splatting (Gaussians).

**·Exact Wave Splatting (WS) Algorithm:** the exact wave splatting algorithm performs CGH using alpha wave blending described in the main paper. Since occlusion is explicitly described by alpha wave blending, prior methods that perform occlusion handling can also be easily realized using WS, as we will show in S2.3. Baselines that fall into this category include: Point cloud WS (sparse point cloud), Polygon WS (mesh), and our exact Gaussian Wave Splatting (Gaussians).

**·Silhouette** **Method**: The algorithms that lies in this category are all prior methods that implement visibility tests with binary apertures, including Chen & Wilkinson [7] (sparse point cloud) and the silhouette method (mesh) proposed by Matsushima et al. [21]. However, we show that with some rearrangement of equations, this can be exactly realized using Wave Splatting. We note that this classical method encom-passes most occlusion-handling methods, which reject or at-tenuate wavefronts from the rear using binary or translucent masks [7,29].

These three classes of algorithms sequentially processes each primitive and adds up their wavefront contribution at the SLM plane. Within these three, the Naïve Wave Splatting algorithm is specifically suited for per-pixel parallelization since noorder in-formation and no alpha masking (which corresponds to a convolu-tion in Fourier domain as described in the main paper) is required. Therefore, we additionally describe how to implement the per-pixel parallelizable version of the Naïve Wave Splatting algorithm, which also serves as the basis for our efficient CUDA implementation of the fast variant of our Gaussian Wave Splatting algorithm.

### S2.1 Naïve Wave Splatting Algorithm

The Naïve Wave Splatting (WS) algorithm simply calculates the wavefront contribution of each primitive at the SLM plane and sums them up. We outline the sequential version of the Naïve WS algorithm using Gaussian primitives in Algorithm 1, and describe the per-pixel parallelized version in Section S2.4.

$$
\begin{aligned}
&\textbf{Algorithm 1: Naïve Gaussian Wave Splatting, sequential version}\\[1mm]
&\triangleright\ \text{No need to sort primitives.}\\[1mm]
&\textbf{Input: } K \ \text{(Number of primitives)}\\
&\textbf{Input: } z_k,o_k,c_k,S_k,J_k,R_k,\mu_k\ \text{(depth, opacity, color, scale, rotation, center, and Jacobian determinant of the Fourier coordinate transformation of the $k$th Gaussian)}\\
&\textbf{Input: } N_x, N_y \ \text{(Image dimensions)}\\
&\textbf{Output: } u_{\mathrm{SLM}} \ \text{(Wavefront at the SLM plane)}\\[2mm]
&\hat{u}_{\mathrm{SLM}} \leftarrow \mathbf{0}_{N_x\times N_y}
\qquad \triangleright\ \text{Angular spectrum of wavefront at SLM plane}\\[2mm]
&\textbf{foreach } k \in 1\ldots K \ \textbf{do}\\
&\quad \hat{u}_k \leftarrow \det(J_k)\det(S_k)\,\hat{G}\!\left(S_k R_k^{-1} k\right)\,e^{j\,k\cdot \mu_k}
\qquad \triangleright\ \text{Query the angular spectrum of the $k$th Gaussian at the SLM plane using Eq.\ S24}\\
&\quad \hat{u}_{\mathrm{SLM}} \leftarrow \hat{u}_{\mathrm{SLM}} + \hat{u}_k \cdot c_k \cdot o_k
\qquad \triangleright\ \text{Multiply by color and opacity, and add to the SLM angular spectrum}\\
&\textbf{end}\\[2mm]
&u_{\mathrm{SLM}} = \mathcal{F}^{-1}\!\left(\hat{u}_{\mathrm{SLM}}\right)\\
&\textbf{return } u_{\mathrm{SLM}}
\end{aligned}
$$

### S2.2 Exact Wave Splatting Algorithm

At the core of the Exact Wave Splatting (WS) algorithm is alpha wave blending, whichfirst sorts the primitive from front (near SLM) to back (far from SLM) and sequentially processes each primitive. The wavefront of each primitive is sequentially "splatted” onto the SLM plane from near to far and a global transmittance map is simul-taneously updated with the transmittance of each primitive.This transmittance map is a crucial component in alpha wave blending as it contains all the occlusion information.


The above splatting procedure can also be thought of as propagat-ing a wave starting from the SLM plane, and sequentially accumulat-ing the wavefront contributions of primitives that are encountered alongthe process one by one. This can be formulated as a recur-sive equation, relating the accumulated wavefront up to the i-th Gaussian,u1⋯i(r)), by adding the attenuated wavefront of the i-th Gaussian to the previously accumulated wavefront,u1⋯(i-1)(r) after propagation:

$$u_{1\cdots i}(\mathbf {x})=\mathcal {P}\left(u_{1\cdots (i-1)}(\mathbf {x});z_{i}-z_{i-1}\right)+\mathbf {c}_{i}o_{i}T_{i}(\mathbf {x})u_{i}(\mathbf {x})\tag{S25}$$

$$u_{1\cdots 1}(\mathbf {r})=u_{1}(\mathbf {x}),T_{i}(\mathbf {x})=\prod _{j=1}^{i-1}\left(1-o_{j}\left|u_{j}(\mathbf {x})\right|\right)\tag{S26}$$

where ci is the color of theithprimitive By expanding the recursive equation and collapsing the sequential propagations into a single propagation distance using the depth-invariant property of the wave propagation operator, we can reformulate the recursive equation into a summation form:

u1⋯i(x)=P(u1⋯(i-1)(x);zi-zi-1)+cioiTi(x)uix)

$$=\mathcal {P}\left(\mathcal {P}\left(u_{1\cdots (i-2)}(\mathbf {x});z_{i-1}-z_{i-2}\right);z_{i}-z_{i-1}\right)$$

$$+\mathcal {P}\left(\mathbf {c}_{i-1}o_{i-1}T_{i-1}(\mathbf {x})u_{i-1}(\mathbf {x});z_{i}-z_{i-1}\right)$$

$$+\mathbf {c}_{i}o_{i}T_{i}(\mathbf {x})u_{i}(\mathbf {x})$$

$$=\cdots =\sum _{j=1}^{i}\mathcal {P}\left(\mathbf {c}_{j}o_{j}T_{j}(\mathbf {x})u_{j}(\mathbf {x});z_{i}-z_{j}\right)\tag{S27}$$


<!-- Per-pixel transmittance Front to back processing Image plane Gaussian Splatting -->
![](https://web-api.textin.com/ocr_image/external/a759270b28bef00e.jpg)

<!-- Global transmittance map Front to back processing SLM plane -->
![](https://web-api.textin.com/ocr_image/external/ed73968c9799213e.jpg)

**Gaussian Wave Splatting**

Fig. S2. Gaussian Splatting and Gaussian Wave **Splatting.** Gaussian Splatting performs per-pixel alpha blending for all pixels in the rendered image, which is highly suitable for parallelization. Conversely, Gaussian Wave Splatting requires alpha blending to be performed on a global scale with the full image resolution since wave propagation can only be simulated with the full spatial extent of the SLM, and global transmittance map needs to be actively maintained throughout the CGH process. However, both methods share the exact same concept of alpha blending.

We would like to highlight the significance of this collapsible property of wave propagation, which enables this simple summa-tion formulation. After summing all N Gaussians, the accumulated wavefront will be positioned at a depth ofzN. We can then simply propagate the entire wavefront back to the SLM plane, wherez=0adding only a marginal computational cost with a single FFT-based wave propagation [31], arriving at our alpha blending equation described in Eq. 5 of the manuscript:

$$u_{\mathrm {SLM}}(\mathbf {x})=\mathcal {P}\left(\sum _{i=1}^{N}\mathcal {P}\left(\mathbf {c}_{i}o_{i}T_{i}(\mathbf {x})u_{i}(\mathbf {x});z_{N}-z_{i}\right);-z_{N}\right)\tag{S28}$$

$$=\sum _{i}^{N}\mathbf {c}_{i}o_{i}\mathcal {P}\left(u_{i}(\mathbf {x})T_{i}(\mathbf {x});-z_{i}\right)\tag{S29}$$

The formulation of exact WS is almost exactly identical as its ray space counterpart, which is the volume rendering equation widely used in traditional graphics and recent neural rendering works [14,23]. The major difference is that since we are frequently converting between the frequency domain and spatial domain for wave propagation, per-pixel alpha blending is not possible in exact WS but instead requires a global transmittance map to be maintained throughout the process, as illustrated in Figure S2. We specifically outline the pseudocode of Gaussian Wave Splatting in Algorithm 2, but it can be trivially adapted to support other primitive types such as points or triangles simply by replacing the Gaussian angular spectrum in the first line of the forloop with angular spectrums of other primitives.

**Other implementation details.** Under plane wave illumination in the direction kr, the angular spectrum derived in Eq. S24 can be shifted by kr [25]. With this intuition, supporting directional effects using spherical harmonics can be understood as a convolution of the angular spectrum with an angular kernel defined by spherical harmonics [2, 34]. This is discussed in detail in Sec. S4.6. Addition-ally, we match the phase of each wavefront from the primitives to produce multiple coherent wavefronts that constructively interfere, following practices in previous CGH methods [18,24,26].

### S2.3 Silhouette-based Method

Perhaps the most accurate method to address occlusion in prior CGH literature is the silhouette-based method [21],and we outline its pseudocode in Algorithm 3. The silhouette-based method starts from the rearmost polygonPN and accumulates the wavefront contributions that are not attenuated by the front objects, continuing the propagation until it reaches the frontmost polygonP1.The wavefront contribution up to the ith polygonui⋯N,starting from uN⋯N=uN(r),,can be inductively formulated as:

$$u_{i\cdots N}(\mathbf {x})=M_{i}(\mathbf {x})\mathcal {P}\left(u_{i+1\cdots N}(\mathbf {x});z_{i}-z_{i+1}\right)+o_{i}u_{i}(\mathbf {x})\tag{S30}$$

whereMi(x)=1-oiAi(x)is the silhouette mask of a translu-cent polygonPidefined to emulate alpha blending in computer graphics [19]. In this context,Ai represents the binary polygon aperture, and oi denotes the alpha values. This method has shown promising results for high-definition polygon CGH [20].However, its sequential nature, especially the mask profile on the accumu-lated wavefront, complicates intuitive use of the collapse property, and the reliance on discrete apertures makes it difficult to apply to Gaussians. NNotably, computational cost can be significantly reduced by limiting the region of interest for propagation using Babinet'sprinciple [19]. Please refer to Sec. S6 for the full analytical solution for polygon-based methods [1,17,25,35].

**From Alpha Wave Blending to Silhouette-based Methods.** Our alpha wave blending formulation that directly inherits the continu-ous aperture property of Gaussians and composites front to back, generalizes these silhouette-based methods and is compatible with polygons that use binary apertures, as derived in this section and demonstrated in Figs. S9-S20.

To derive the connection between the general alpha wave blend-ing formulation and silhouette-based methods, we start from Eq.S27, after propagating the final wavefront to where the first polygon is located (to match the final depth) and consider color and opacity as translucency applied to the binary aperture profileiAi(x[19].In this setting, the attenuation map Ti is equivalent to∏j=1i-1(1-.ojAj(x)).

$$u_{1\cdots N}(\mathbf {x})=\mathcal {P}\left(\sum _{i=1}^{N}\mathcal {P}\left(o_{i}A_{i}(\mathbf {x})T_{i}(\mathbf {x})u_{i}(\mathbf {x});z_{N}-z_{i}\right);z_{1}-z_{N}\right)$$

(S31)

$$=\sum _{i=1}^{N}\mathcal {P}\left(o_{i}A_{i}(\mathbf {x})T_{i}(\mathbf {x})u_{i}(\mathbf {x});z_{1}-z_{i}\right)\tag{S32}$$

$$=\sum _{i=1}^{N}\mathcal {P}\left(o_{i}A_{i}(\mathbf {x})u_{i}(\mathbf {x})\prod _{j=1}^{i-1}\left(1-o_{j}A_{j}(\mathbf {x})\right);z_{1}-z_{i}\right)\tag{S33}$$

$$=\sum _{i=1}^{N}\mathcal {P}\left(o_{i}A_{i}(\mathbf {x})u_{i}(\mathbf {x})\prod _{j=1}^{i-1}M_{j}(\mathbf {x});z_{1}-z_{i}\right)\tag{S34}$$

We can expand the summation propagating from front to back, following the order of silhouette-based method, and the mask term can be pulled out at the depth of the polygon sequentially, allowing us to arrive at the same recursive formulation to Eq. S30.

$$
\begin{aligned}
&\textbf{Algorithm 2: Exact Gaussian Wave Splatting}\\[1mm]
&\triangleright\ \text{First sort primitives from front (close to SLM) to back (far from SLM) based on depth values.}\\
&\triangleright\ \mathcal{P}(u,z,\lambda)=\mathcal{F}^{-1}\!\big(\mathcal{F}(u)\,H(\lambda,z)\big)\ \text{is the ASM wave propagation operator and $H$ is the angular transfer function.}\\[2mm]
&\textbf{Input: } K\ \text{(Number of primitives)}\\
&\textbf{Input: } z_k,o_k,c_k,S_k,J_k,R_k,\mu_k\ \text{(depth, opacity, color, scale, rotation, center, and Jacobian determinant of the Fourier coordinate transformation of the $k$th Gaussian)}\\
&\textbf{Input: } N_x,N_y\ \text{(Image dimensions)}\\
&\textbf{Input: } \lambda\ \text{(Illumination wavelength)}\\
&\textbf{Input: } t_{\mathrm{eps}}\ \text{(Threshold for low alpha value, used to ignore low transmittance primitives. We set }t_{\mathrm{eps}}=\tfrac{1}{255}\text{ following 3DGS [14].)}\\
&\textbf{Input: } t_{\mathrm{binarize}}\ \text{(Threshold to binarize alpha. Used to realize the disk-based occlusion handling described in Chen \& Wilkinson [7].)}\\[1mm]
&\textbf{Output: } u_{\mathrm{SLM}}\ \text{(Wavefront at the SLM plane)}\\[2mm]
&u_{\mathrm{SLM}} \leftarrow \mathbf{0}_{N_x\times N_y}
\qquad \triangleright\ \text{Wavefront at SLM plane}\\
&T \leftarrow \mathbf{1}_{N_x\times N_y}
\qquad \triangleright\ \text{Initialize transmittance map}\\[2mm]
&\textbf{foreach } k \in 1\ldots K \ \textbf{do}\\
&\quad \hat{u}_k \leftarrow \det(J_k)\det(S_k)\,\hat{G}\!\left(S_k R_k^{-1} k\right)
\qquad \triangleright\ \text{Query the angular spectrum of the $k$th Gaussian at the shifted hologram space using Eq.\ S24}\\
&\quad u_{\mathrm{SLM}} \leftarrow u_{\mathrm{SLM}} + \mathcal{P}\!\left(T\cdot u_k, z_k, \lambda\right)\cdot c_k \cdot o_k\\
&\qquad \triangleright\ \text{Propagate the masked wavefront to the SLM plane, multiply by color/opacity, and accumulate}\\
&\quad \alpha_k \leftarrow o_k\cdot |u_k|
\qquad \triangleright\ \text{Compute alpha map from primitive opacity and primitive wavefront amplitude}\\
&\quad \alpha_k \leftarrow \alpha_k \cdot (\alpha_k > t_{\mathrm{eps}})
\qquad \triangleright\ \text{Ignore low alpha values like in Gaussian Splatting [14]}\\
&\quad \textbf{if use disk-based occlusion handling then}\\
&\qquad \alpha_k \leftarrow \alpha_k > t_{\mathrm{binarize}}
\qquad \triangleright\ \text{Implement visibility tests using binary apertures as in Chen \& Wilkinson [7]}\\
&\quad \textbf{end if}\\
&\quad T \leftarrow T\cdot (1-\alpha_k)
\qquad \triangleright\ \text{Update the transmittance map}\\
&\textbf{end}\\[2mm]
&\textbf{return } u_{\mathrm{SLM}}
\end{aligned}
$$

$$
\begin{aligned}
&\textbf{Algorithm 3: Silhouette-based Method}\\[1mm]
&\triangleright\ \text{First sort primitives from back (far from SLM) to front (close to SLM) based on depth values.}\\
&\triangleright\ \mathcal{P}(u,z,\lambda)=\mathcal{F}^{-1}\!\big(\mathcal{F}(u)\,H(\lambda,z)\big)\ \text{is the ASM wave propagation operator and $H$ is the angular transfer function.}\\[2mm]
&\textbf{Input: } K\ \text{(Number of primitives)}\\
&\textbf{Input: } z_k,o_k,c_k\ \text{(depth, opacity, and color of the $k$th primitive)}\\
&\textbf{Input: } N_x,N_y\ \text{(Image dimensions)}\\
&\textbf{Input: } \lambda\ \text{(Illumination wavelength)}\\
&\textbf{Output: } u_{\mathrm{SLM}}\ \text{(Wavefront at the SLM plane)}\\[2mm]
&u \leftarrow 0
\qquad \triangleright\ \text{Initialize accumulated wavefront}\\[2mm]
&\textbf{foreach } k \in 1\ldots K \ \textbf{do}\\
&\quad \textbf{if } k = 1 \ \textbf{then}\\
&\qquad u' \leftarrow u
\qquad \triangleright\ \text{Processing first primitive so previous accumulated wavefront is zero}\\
&\quad \textbf{else}\\
&\qquad u' \leftarrow \mathcal{P}(u, z_k, \lambda)
\qquad \triangleright\ \text{Propagate previous accumulated wavefront to current depth}\\
&\quad \textbf{end if}\\
&\quad u_k \leftarrow \text{Generate object wavefront}(k)\\
&\quad u_k \leftarrow \mathcal{P}(u_k, z_k, \lambda)
\qquad \triangleright\ \text{Propagate object wavefront to its depth}\\
&\quad u \leftarrow (1-|u_k|\cdot o_k)\cdot u' + u_k \cdot c_k \cdot o_k\\
&\qquad \triangleright\ \text{Combine previous accumulated wavefront and current object wavefront to get new accumulated wavefront}\\
&\quad u \leftarrow \mathcal{P}(u, -z_k, \lambda)
\qquad \triangleright\ \text{Propagate accumulated wavefront back to SLM plane}\\
&\textbf{end}\\[2mm]
&u_{\mathrm{SLM}} \leftarrow u\\
&\textbf{return } u_{\mathrm{SLM}}
\end{aligned}
$$


### S2.4 Fast Naïve Wave Splatting Algorithm

Since no order information and alpha blending is need in the Naïve WS algorithm, it is trivial to parallelize and can be efficiently imple-mented in CUDA.

Whether to parallelize over pixels or primitives, however, is purely a design choice that depends on the number of primitives and the target hologram resolution. Since we are given a 3D model with a fixed number of primitives and the number of the pixels in the hologram is usually larger than the number of primitives, we decided to parallelize over pixels to achieve maximum gain.

We roughly outline our how the kernel launches and memory allocation is defined in our CUDA implementation of the Fast Naïve WS algorithm in Algorithm 4.

### S2.5 Details on 2DGS Models

We use the open source gsplat [33] library to optimize 2DGS mod-els for Gaussian Wave Splatting CGH calculation. All models are optimized using default parameters defined in the open source code base.

To flexibly control the number of the optimized Gaussians in the final model to match the number of optimized Gaussians with the number of triangles in the mesh models for fair comparison, we used the 3DGS-MCMC densification strategy [15] which is also supported in gsplat. We additionally optimized 2DGS models with a maximum of 1M Gaussians for video results oof focal stacks from various novelI views.

### S2.6 Details on 2DGS-OIT Models

We implement custom CUDA forward and backward kernels and integrate them in gsplat to optimize 2DGS-OIT models that are used for the fast variant of Gaussian Wave Splatting CGH. Since the OIT image formation is different than that of 2DGS,the gra-dients of the model parameters need to be re-derived. Here, we show derivations of several intermediate gradient functions that can be easily integrated with existing Gaussian Splatting software frameworks, and refer the readers to the extensive writeup provided by the gsplat authors for full gradient derivations [33].

In 2DGS-OIT, the color of each pixel being rendered is represented as:

$$\mathbf {c}\approx \sum _{i=1}^{N}\mathbf {c}_{i}α_{i}=\sum _{i=1}^{N}\mathbf {c}_{i}\mathcal {G}_{i}o_{i}\tag{S35}$$

where c is the final rendered pixel color, ci,αioi∈Rare the color, alpha, opacity, and opacity of theithGaussian, respectively,and Gi is the splatted 2D Gaussian value evaluated at the location of the pixel currently being rendered.

Since ci and αii are independent of each other, the gradient for-mulas ofαii and ci with respect to the loss L is trivial:

$$\frac {\partial \mathcal {L}}{\partial α_{i}}=\mathbf {c}_{i}\cdot \frac {\partial \mathcal {L}}{\partial \mathbf {c}}\tag{S36}$$

$$\frac {\partial \mathcal {L}}{\partial \mathbf {c}_{i}}=a_{i}\cdot \frac {\partial \mathcal {L}}{\partial \mathbf {c}}\tag{S37}$$

Other gradients, such as gradients with respect to opacities and spherical harmonics coefficients, are the same as the gradients in original 2DGS, and we refer the readers to the gsplat writeup [33] for more details.

To optimize a 2DGS-OIT model, wefirst pretrain a 2DGS model with the 3DGS-MCMC strategy and initialize the 2DGS-OIT model with means and rotations of the optimized Gaussians from 2DGS. We do not densify Gaussians throughout the 2DGS-OIT optimiza-tion process. We observe that 2DGS-OIT models converge much faster and is more stable to optimize with this pretrained 2DGS ini-tialization. We use degree 3 spherical harmonics (16 SH coefficients) to model the view-dependent opacity of each Gaussian. All other optimization configurations are the same as that of 2DGS.

$$
\begin{aligned}
&\textbf{Algorithm 4: Fast Naïve Gaussian Wave Splatting, parallelized over pixels}\\[2mm]
&\textbf{Input: } K \ \text{(Number of primitives)}\\
&\textbf{Input: } z_k,o_k,c_k,S_k,J_k,R_k,\mu_k \ \text{(depth, opacity, color, scale, Jacobian det., rotation, center of the $k$-th Gaussian)}\\
&\textbf{Input: } N_x, N_y \ \text{(Image dimensions)}\\
&\textbf{Output: } u_{\mathrm{SLM}} \ \text{(Wavefront at the SLM plane)}\\[2mm]
&\hat{u}_{\mathrm{SLM}} \leftarrow \mathbf{0}_{N_x\times N_y}
\qquad \text{(Angular spectrum of wavefront at SLM plane)}\\[2mm]
&\textbf{Host code:}\\
&\quad \mathrm{gridDim} \leftarrow \left(\frac{N_x}{B_x}, \frac{N_y}{B_y}\right)
\qquad \text{(Each thread processes one pixel)}\\
&\quad \mathrm{blockDim} \leftarrow (B_x,B_y)\\
&\quad \hat{u}_{\mathrm{SLM}} \leftarrow 0
\qquad \text{(Initialize output array in device memory)}\\
&\quad \texttt{ComputePixelWavefrontKernel}\langle\!\langle\!\langle \mathrm{gridDim},\mathrm{blockDim}\rangle\!\rangle\!\rangle
\left(z_k,o_k,c_k,\ldots,\mu_k, K, \hat{u}_{\mathrm{SLM}}\right)\\[2mm]
&\textbf{Function }\texttt{ComputePixelWavefrontKernel}(\ldots, K, \hat{u}_{\mathrm{SLM}}):\\
&\quad \text{Calculate global pixel coordinates:}\\
&\quad x \leftarrow \mathrm{blockIdx.x}\cdot \mathrm{blockDim.x} + \mathrm{threadIdx.x}\\
&\quad y \leftarrow \mathrm{blockIdx.y}\cdot \mathrm{blockDim.y} + \mathrm{threadIdx.y}\\
&\quad \textbf{if } x < N_x \ \textbf{and}\ y < N_y \ \textbf{then}\\
&\qquad \textbf{for } k = 1 \ \textbf{to}\ K \ \textbf{do}\\
&\qquad\quad \text{Process each primitive sequentially for this pixel:}\\
&\qquad\quad \hat{u}_k[x,y] \leftarrow
\det(J_k)\det(S_k)\,\hat{G}\!\left(S_k R_k^{-1} k\right)\,e^{j\,k\cdot\mu_k}[x,y]\\
&\qquad\quad \text{(Query the angular spectrum of the $k$-th primitive at $[x,y]$ using Eq.\ S24)}\\
&\qquad\quad \hat{u}_{\mathrm{SLM}}[x,y] \leftarrow
\hat{u}_{\mathrm{SLM}}[x,y] + \hat{u}_k[x,y]\;H(z_k,\lambda)[x,y]\cdot c_k\cdot o_k\\
&\qquad\quad \text{(Propagate by depth using angular transfer function $H$ in ASM)}\\
&\qquad \textbf{end for}\\
&\quad \textbf{end if}\\[2mm]
&\textbf{Back on host:}\\
&u_{\mathrm{SLM}} \leftarrow \mathcal{F}^{-1}\!\left(\hat{u}_{\mathrm{SLM}}\right)
\qquad \text{(Inverse Fourier transform of result)}\\
&\textbf{return } u_{\mathrm{SLM}}
\end{aligned}
$$

#### S2.7 Details on thne Efficient CUDA Implementation of Fast Gaussian Wave Splatting

We implement the fast version of our Gaussian Wave Splatting using custom CUDA kernels following the logic described in Algorithm 4. We spawn 1024 threads for each block (32 in both height and width dimensions of the hologram), and sequentially process all Gaussians in each kernel call. This CUDA kernel is integrated in our hsplat library so that it works seamlessly with PyTorch.

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 111. Publication date: August 2025. -->

<!-- Gaussian Wave Splatting for Computer-Generated Holography-Supplementary Material ·111:9 -->

## S3 Additional Details on Hardware

<!-- laser lens SLM lens Fourier filter lens -->
![](https://web-api.textin.com/ocr_image/external/807e8fb0f6f309a0.jpg)

Fig.S3. **Holographic display prototype used for the experimental** results.

**Experimental** **setup.** To experimentally validate our algorithms, we build a holographic display benchtop prototype using a FISBA READYBeam™M Bio2 fiber-coupled module with three optically aligned laser diodes with wavelengths of 638, 520, and 488 nm, respectively, and a Holoeye PLUTO phase-only liquid crystal on silicon (LCOS) SLM with a resolution of1920×1080 pixels, a pixel pitch of8μm and a precision of 8 bits. We follow an optical configuration similar to those used in Choi etal. [9] and Shi et al. [29], which is shown in Fig. S3. Color images are captured with separate exposures for each wavelength and combined in post-processing. All images are captured with a FLIR Grasshopper3 2.3 MP color USB3 vision sensor. In our setup, the depth range in hologram space is approximately 1cm, which is equivalent to total depth range of 2D in view space, from optical infinity to approx. 0.5 m.

**Phase** **encoding.** Our CGH algorithm encodes Gaussian-based scene representations into a complex-valued wavefront, similar to other primitive-based methods. While one can build a hard-ware setup with multiple SLMs to modulate complex-valued wave-fronts [27, 28], most holographic display setups use phase-only SLMs, requiring phase encoding techniques. To encode the complex-valued wavefront splatted onto the SLM plane into a phase-only pat-tern, we use the double-phase amplitude coding method (DPAC) as described in recent literature [13, 18, 29]. The double-phase method directly encodes amplitude and phase into two phase values. Specif-ically, this method converts a complex-valued wavefrontjφinto two phase values,P1andP2

$$P_{1}=a-\cos ^{-1}φ\tag{S38}$$

$$P_{2}=a+\cos ^{-1}φ,\tag{S39}$$

and interlacesP1andP2like a checkerboard pattern [18].

![](https://web-api.textin.com/ocr_image/external/24227b33e00f70a5.jpg)

Fig. S4. **Spatially varying, calibrated LUTs.** We visualize the spatially varying, calibrated lookup table (LUT) for red, green, and blue channel using the described procedure. This LUT maps the phase difference to the 8-bit image index that is dictated by the SLM. The blue line represents the mean values across all pixels, while the gray shades indicate the standard deviation over all pixels. For aIl pixels, we rectify the LUT by assigning a very large value to ensure that the nearest neighbor search does not return values exceeding π. Note that discontinuities indicate an inability to represent certain phase differences, resulting in image quality degradation. For a better illustration of this, we show an unideal LUT for the red channel; however, in our experiments, we use a better-calibrated LUT for red as well as illustrated for the other channels.

**Hardware** **calibration** To address hardware imperfections,we account for laser beam intensity variations and perform spatially varying lookup table (LUT) calibration [9,29,30].The calibration procedure is as follows: first, we carefully align the setup, ensur-ing that the camera sensor is focused on the Fourier plane, and match the filter size optimal for the double-phase method [29].Next, we set the initial reference phase levelto 127,construct checker-board patterns, and incrementally increase the difference between P2and P1, and vice versa, measuring the correspondingintensity per2x2superpixel to generate the phase LUT (see Fig. S4). To avoid phase-wrapping artifacts, we use 3πrange modulation for each wavelength [18].

We observed that adding additional LUT entries for reference levels ranging from 42 (corresponding to -π in 3π modulation) to 212 (corresponding to+πin 3π modulation) and addressing anti-aliasing also marginally improves image quality. While we do not claim the calibration techniques as our contribution, we open-source the code used for calibration along with hsplat¹.

## S4 Additional Simulation Results

In this section, we report and extennsive set of baseline comparisons and ablation studies to verify the effectiveness of Gaussian Wave Splatting. In addition to the three default baselines presented in the main paper, here we compare our method against another three, re-sulting in total of six baseline comparisons. We provide an overview of each baseline in Table. 1.

### S4.1 Extended Quantitative Baseline Comparisons

We show per-scene quantitative comparisons with the the extended set of baseline CGH methods in terms of PSNR, SSIM, and LPIPS in Table 2 and 3. We evaluate in-focus image quality by merge simulated focal stacks rendered from the generated holograms into an all-in-focus image using RGBD masks computed from depth

¹https://github.com/computational-imaging/hsplat

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 111. Publication date: August 2025. -->

<!-- 111:10 · Choi, Chao et al. -->

<table border="1" ><tr>
<td>Method</td>
<td>3D<br>representation</td>
<td>Description</td>
</tr><tr>
<td>Naïve</td>
<td>Sparse<br>point cloud</td>
<td>Simply treats each point as a pixel and adding up wavefront at the SLM plane without any occlusion handling.</td>
</tr><tr>
<td>Chen & Wilkinson [7]<br>(in main paper)</td>
<td>Sparse<br>point cloud</td>
<td>Treats each point as a fully opaque disk that can potentially block points behind it based on visibility tests.<br>The disk size is a tunable parameter.</td>
</tr><tr>
<td>Wave Splatting</td>
<td>Sparse<br>point cloud</td>
<td>Treats each point as an isotropic Gaussian and uses Wave Splatting and alpha wave blending to splat points onato the SLM. The Gaussian scale is a tunable parameter.</td>
</tr><tr>
<td>Naïve</td>
<td>Dense point<br>cloud/RGBD</td>
<td>Each point exactly corresponds to one pixel and the depth of each point is extracted from ground truth depth maps.</td>
</tr><tr>
<td>Matsushima et al.[21]<br>(in main paper)</td>
<td>Mesh</td>
<td>Each triangle is fully opaque and can block triangles behind it.</td>
</tr><tr>
<td>Wave Splatting</td>
<td>Mesh</td>
<td>A different realization of the same algorithm proposed by Matsushima et al. [21] using Wave Splatting.</td>
</tr><tr>
<td rowspan="2">Ours (fast)<br>(in main paper)<br>Ours(exact)<br>(in main paper)</td>
<td>Gaussians</td>
<td>The fast variant of Gaussian Wave Splatting that converts 2DGS-OIT models to holograms using approximated aIpha wave blending (order-invariant transparency).</td>
</tr><tr>
<td>Gaussians</td>
<td>The exact variant of Gaussian Wave Splatting that converts 2DGS models to holograms using exact alpha wave blending.</td>
</tr></table>

Table 1. **Baseline** **methods.** In this table, we describe the input 3D representation and algorithm overview for each baseline method.We compare our Gaussian Wave Splatting algorithm with six other primitives-based CGH baselines.

<table border="1" ><tr>
<td>Method-3D representation</td>
<td>Lego</td>
<td>Chair</td>
<td>Hotdog</td>
<td>Materials</td>
<td>Mic</td>
<td>Ship</td>
<td>Avg.</td>
</tr><tr>
<td>Naïve-Point Cloud</td>
<td>10.55/0.66/0.34</td>
<td>14.67/0.77/0.20</td>
<td>14.59/0.67/0.31</td>
<td>15.89/0.72/0.26</td>
<td>22.63/0.90/0.11</td>
<td>15.75/0.59/0.35</td>
<td>15.68/0.72/0.26</td>
</tr><tr>
<td>Chen & Wilkinson [7]-Point Cloud</td>
<td>12.50/0.68/0.31</td>
<td>15.86/0.79/0.18</td>
<td>16.55/0.69/0.28</td>
<td>16.77/0.75/0.23</td>
<td>24.26/0.91/0.09</td>
<td>17.45/0.63/0.32</td>
<td>17.23/0.74/0.23</td>
</tr><tr>
<td>Wave Splatting-Point Cloud</td>
<td>12.97/0.69/0.29</td>
<td>16.39/0.80/0.17</td>
<td>16.84/0.70/0.27</td>
<td>16.90/0.75/0.22</td>
<td>24.82/0.92/0.08</td>
<td>17.76/0.64/0.31</td>
<td>17.61/0.75/0.22</td>
</tr><tr>
<td>Naiive-RGBD</td>
<td>25.84/0.90/0.12</td>
<td>24.42/0.92/0.08</td>
<td>28.75/0.94/0.13</td>
<td>29.19/0.93/0.10</td>
<td>30.25/0.97/0.04</td>
<td>24.31/0.85/0.22</td>
<td>27.13/0.92/0.11</td>
</tr><tr>
<td>Matsushima et al.[21]-Mesh</td>
<td>19.27/0.75/0.24</td>
<td>18.29/0.82/0.15</td>
<td>22.92/0.79/0.22</td>
<td>19.67/0.81/0.19</td>
<td>24.16/0.94/0.07</td>
<td>20.32/0.71/0.27</td>
<td>20.77/0.80/0.19</td>
</tr><tr>
<td>Wave Splatting-Mesh</td>
<td>18.89/0.74/0.25</td>
<td>17.93/0.81/0.15</td>
<td>22.65/0.77/0.23</td>
<td>19.41/0.80/0.20</td>
<td>23.19/0.93/0.08</td>
<td>20.24/0.70/0.27</td>
<td>20.38/0.79/0.20</td>
</tr><tr>
<td>Ours (fast)-Gaussians</td>
<td>25.24/0.90/0.12</td>
<td>25.16/0.91/0.08</td>
<td>29.82/0.95/0.08</td>
<td>27.93/0.93/0.10</td>
<td>28.79/0.95/0.05</td>
<td>26.43/0.86/0.19</td>
<td>27.23/0.92/0.10</td>
</tr><tr>
<td>Ours(exact)-Gaussians</td>
<td>27.67/0.90/0.11</td>
<td>26.43/0.92/0.08</td>
<td>30.15/0.94/0.12</td>
<td>28.49/0.92/0.10</td>
<td>29.40/0.96/0.04</td>
<td>25.64/0.84/0.22</td>
<td>27.96/0.91/0.11</td>
</tr></table>

Table 2. **Quantitative performance of different CGH algorithms on the Blender [23] dataset.** We evaluate the image quality of 3D holograms generated using our Gaussian Wave Splatting algorithm and various baseline primitives-based CGH methods in terms of PSNR (↑), SSIM (↑),and LPIPS (↓). All point cloud methods suffer from poor image quality due to the overly dim images with black holes. CGH from mesh outperforms point cloud methods,but high frequency details still cannot be reconstructed with per-face colors. CGH from RGBD images achieves much better quality, but still trails Gaussian WVave Splatting due to the unnatural ringing artifacts at depth discontinuities. Both exact and fast variants of Gaussian Wave Splatting achieve superior results over all baseline methods.

<table border="1" ><tr>
<td>Method-3D representation</td>
<td>Kitchen</td>
<td>Counter</td>
<td>Stump</td>
<td>Room</td>
<td>Garden</td>
<td>Bicycle</td>
<td>Avg.</td>
</tr><tr>
<td>Naïve-Point Cloud</td>
<td>6.67/0.06/0.72</td>
<td>7.87/0.12/0.75</td>
<td>11.48/0.03/0.72</td>
<td>9.85/0.10/0.76</td>
<td>7.39/0.02/0.73</td>
<td>11.07/0.04/0.74</td>
<td>9.05/0.06/0.74</td>
</tr><tr>
<td>Chen & Wilkinson [7]-Point Cloud</td>
<td>10.20/0.15/0.72</td>
<td>7.86/0.12/0.74</td>
<td>11.60/0.03/0.72</td>
<td>9.41/0.03/0.74</td>
<td>6.60/0.00/0.75</td>
<td>10.46/0.01/0.69</td>
<td>9.35/0.06/0.73</td>
</tr><tr>
<td>Wave Splatting-Point Cloud</td>
<td>10.79/0.26/0.59</td>
<td>7.86/0.12/0.74</td>
<td>11.61/0.03/0.72</td>
<td>9.41/0.03/0.74</td>
<td>6.60/0.00/0.75</td>
<td>10.46/0.01/0.69</td>
<td>9.45/0.07/0.70</td>
</tr><tr>
<td>Naiive-RGBD</td>
<td>17.79/0.67/0.36</td>
<td>22.13/0.76/0.40</td>
<td>17.33/0.38/0.54</td>
<td>24.26/0.74/0.44</td>
<td>16.14/0.20/0.49</td>
<td>17.44/0.44/0.48</td>
<td>19.18/0.53/0.45</td>
</tr><tr>
<td>Matsushima et al. [21]-Mesh</td>
<td>14.74/0.23/0.65</td>
<td>12.47/0.35/0.68</td>
<td>18.69/0.26/0.65</td>
<td>17.15/0.51/0.64</td>
<td>15.18/0.18/0.62</td>
<td>16.80/0.20/0.65</td>
<td>15.84/0.29/0.65</td>
</tr><tr>
<td>Wave Splatting-Mesh</td>
<td>14.66/0.21/0.65</td>
<td>12.36/0.32/0.68</td>
<td>18.64/0.25/0.65</td>
<td>17.11/0.49/0.64</td>
<td>15.09/0.16/0.62</td>
<td>16.79/0.19/0.64</td>
<td>15.77/0.27/0.65</td>
</tr><tr>
<td>Ours (fast)-Gaussians</td>
<td>22.63/0.82/0.19</td>
<td>20.25/0.72/0.41</td>
<td>21.68/0.48/0.47</td>
<td>23.19/0.82/0.42</td>
<td>15.29/0.25/0.52</td>
<td>21.18/0.49/0.49</td>
<td>20.70/0.60/0.42</td>
</tr><tr>
<td>Ours (exact)-Gaussians</td>
<td>23.99/0.77/0.23</td>
<td>23.33/0.74/0.38</td>
<td>22.16/0.49/0.44</td>
<td>25.12/0.78/0.41</td>
<td>18.11/0.23/0.47</td>
<td>21.50/0.48/0.47</td>
<td>22.37/0.58/0.40</td>
</tr></table>

**Table 3. Quantitative performance of different CGH algorithms on the Mip-NeRF 360 [3] dataset.** We evaluate the image quality of 3D holograms generated using our Gaussian Wave Splatting algorithm and various baseline primitives-based CGH methods in terms of PSNR (↑), SSIM (↑), and LPIPS (↓). All point cloud methods suffer from poor image quality due to the overly dim images with black holes. CGH from mesh outperforms point cloud methods, but high frequency details still cannot be reconstructed with per-face colors. CGH from RGBD images achieves much better quality, but still trails Gaussian Wave Splatting due to the unnatural ringing artifacts at depth discontinuities. Both exact and fast variants of Gaussian Wave Splatting achieve superior results over all baseline methods.

maps rendered from optimized 2DGS models, and compare this all-in-focus image with ground truth images from the training dataset. Both variants of our Gaussian Wave Splatting algorithm consistently outperform other primitive-based CGH algorithms across all image quality metrics and all scenes.

All sparse point cloud methods suffer from low image quality due to the extreme sparsity of primitives, leading to overly dark images or images with holes. CGH from mesh cannot reconstruct sharp details unless a disproportionate number of triangles is used. Although RGBD CGH is expected to be the upper bound of all CGH methods since the hologram is directly synthesized from a ground truth all-in-focus RGB image and its corresponding depth map, it trails Gaussian Wave Splatting (GWS) since there significant ringing artifacts at depth discontinuities, while GWS achieves a smoother blur due to the summation of different Gaussian kernels and effectively hides the artifacts. Both of our GWS variants greatly outperforms all other baselines, achieving a superior 5-11 dB average PSNR improvement.

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 111. Publication date: August 2025. -->

<!-- Gaussian Wave Splatting for Computer-Generated Holography-Supplementary Material · 111:11 -->

### S4.2 Extended Qualitative Baseline Comparisons

We show focal stacks and zoom-in patches of focal slices generated from holograms synthesized using different CGH baselines and 3D representations in Figures S9 to S20.

Without occlusion handling, applying the the Naïve algorithm on sparse point clouds results in over-saturated colors since the wavefront of all points are simply added up. With occlusion handling using disk-based visibility tests as described in Chen & Wilkinson [7] or using alpha wave blending, the colors are more accurate. However,the inherent sparseness of point clouds significantly limits the image quality of point cloud-based CGH, leading to overly dim images with holes. This issue is especially prominent for in-the-wild captured 3D reconstruction datasets such as Mip-NeRF 360 [3], where the SfM point clouds are simply too sparse to provide dense coverage of object surfaces, such as the bicycle or garden scene. With dense point cloud representations like RGBD images, image quality greatly improves, but still suffers from ringing artifacts at depth discontinuities.

CGH from meshes using the silhouette method proposed by Mat-sushima et al. [21] and alpha wave blending achieves decent image quality, yet high frequency details cannot be reconstructed due to the per-face color representation that is used for polygon-based CGH.

Both variants of our Gaussian Wave Splatting (GWS) algorithm achieves the best image quality compared to all six other baselines. From the zoomed-in crops from focal slices, we see that GWS accu-rately reconstructs sharp details in focused regions and synthesizes more natural blur in defocus regions. Compared with polygon-based models, GWS also achieves superior image quality while using an equal or reduced number of geometric primitives compared to the mesh models.

### S4.3 3D Focal Stacks of Novel Views

We show focal stacks generated from holograms synthesized at different camera viewpoints using our exact Gaussian Wave Splat-ting algorithm in Figure S21.We follow the Holographics pipeline described in Section S1 to generate a hologram from an optimized 2DGS model given a specific viewpoint and camera intrinsics. We see that both high quality novel view synthesis and natural 3D focus effects are accurately reproduced at all views, demonstrating the robustness and effectiveness of Gaussian Wave Splatting. Please refer to the supplemental video for the circular smooth trajectory

<!-- 1e6 Ours (Fast) Runtime Ours (Exact) Runtime 104 (eleos Hol)SueIsSneOaEnN 10³ 1e5 102 101 10° 1e4 1024 2048 1024 2048 (2leus Bol) SPuo:as ul ouiaun8 Hologram Resolution Hologram Resolution -->
![](https://web-api.textin.com/ocr_image/external/5fe810d415520bb3.jpg)

Fig. S5. **Runtime comparisons of fast and exact GWS.** We show Gauss-ian Wave Splatting CGH calculation time using varying target hologram resolutions and number of Gaussians as a 2D heatmap. An isocurve repre-senting the runtime of 100 seconds is plotted as a white dashed line. Fast GWS achieves nearly 30x speedup over exact GWS, and can generate holo-grams of much higher resolution and fidelity, which is positively correlated to the number of Gaussians, compared to theexact method given the same runtime.

of all novel viewpoints and corresponding experimentally captured focal stacks.

### S4.4 Sparse Point Cloud CGH Ablation Studies

We perform various ablation studies on CGH from sparse point clouds. First, we ablate the disk size described in Chen & Wilkinson [7]. This is a crucial parameter that determines the spatial extent of the mask that is used to perform visibility tests of points. In our reimplementation of the method, we use the parameter teps described in Algorithm 2 to control the disk size. From Fig S22, we see that the CGH result is highly sensitive to the disk size as a larger disk (smaller threshold) more aggressively blocks points when performing visibility tests, leading to dimmer images. Smaller disk sizes, on the other hand, could lead to over-saturated images due to lenient visibility tests and light leakage.

Secondly, we ablate the Gaussian scale parameter when apply-ing Wave Splatting to sparse point clouds and treating each point as an isotropic Gaussian. We describe the scale of each isotropic Gaussian as a multiple of the pixel pitch of the SLM. From Figure S23, we see that images are dim when the Gaussian scale is small and becomes brighter as the Gaussian scale increases due to larger spatial coverage with bigger Gaussians.

From these two ablation studies, wesee that sparse point cloud representations are not ideal for photorealistic CGH due to its bad 3D spatial coverage nature and the need of heuristically tuning point sizes to achieve barely passing image quality. The only way to potentially achieve photorealistic quality is by using RGBD images or dense point clouds.

### S4.5 Runtime Comparisons

We compare the runtime of fast and exact Gaussian Wave Splatting in Fig. S5. We vary the number of Gaussian primitives used and the target hologram resolution and plot the runtimes as a 2D heatmap. An isocurve corresponding to a runtime of 100 seconds is plotted as a white dashed line. Fast GWS is able to synthesize higher resolution holograms using more primitives compared to exact GWS given the same runtime, which can be observed from Fig. S5 as the fast GWS isocurve is to the top-left of the exact GWS isocurve. Given the same number of primitives and target hologram resolution, fast GWS achieves a nearly 30×speedup over exact GWS.

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article111. Publication date: August 2025. -->

<!-- 111:12· Choi,Chao et al. -->

### S4.6 Additional Discussion on View-Dependent Effects

<!-- θy=90∘ ky $+\frac {1}{2p}\uparrow k_{y}$ Y2¹(k) Y21(k) SLM bandwidth kx $-\frac {1}{2p}$ {}2pkx 10 -->
![](https://web-api.textin.com/ocr_image/external/e9e5f95a185c19f6.jpg)

<!-- Y22(k) Spherical harmonics Directional effects -->
![](https://web-api.textin.com/ocr_image/external/c7ddcd4cbb33c798.jpg)

within SLM bandwidth

Fig.S6. **Limited** **SLM** **bandwidth.** On the left, we show the angular profiles of spherical harmonics,i.e.,Y12(k)andY22(k).These are queried from all angles over the hemisphere, ranging from -90deg tto+9deg for both the x-andy--axes.The SLM(with 8μmpixel pitch in our case) supports only a limited range of angular support, which we found to be very uniform across the entire region. Colormaps on the right denote the normalized amplitude value.

In Fig. S6, we visualize the full angular emission profile of a spherical harmonics basis (second degree, the first two orders) over the hemisphere. This map can be interpreted as the angular emis-sion profile, or the amplitude of the desired angular spectrum for holograms. Unfortunately, most current holographic displays only support a limited space-bandwidth product, restricting the angular range due to the pixel pitch size, which is typically a few degrees. This is visualized as the red box in the center. From this, we observe that the angular emission withinthe range of angles supported by the SLM is relatively uniform, motivating us to approximate the directional effects using zeroth-order spherical harmonics.

Nevertheless, here we discuss an approach to incorporate full directional effects in our Gaussian Wave Splatting. The classical approach to control the angular profile, such as random phase meth-ods, or pioneering work in polygon-based method iterature [1,2, 17,26,36] can be understood in a more principled manner with this discussion. Gaussian Splatting uses spherical harmonics (SH) to represent view dependence [4,11,14].They form a complete set of orthonormal bases, and typically, the first few coefficients are optimized for each color channel. Here, we discuss how these coefficients can be incorporated into our holograms per basis.

Directional effects in primitive-based CGHs have primarily been discussed in the context of representing the reflectance distribution of surfaces [25]. Pioneering works have attempted to control the angular emission profile using sub-triangles [17] and appropriate phase profiles for them. Yeom et al. demonstrated that the desired reflectance distribution could be approximated as a convolution between the angular spectrum of the mesh and the angular distri-bution [2,34]. In our general GWS formulation,this concept can be adapted as follows:

$$\hat {u}_{\mathrm {SH}_{l}^{m}}(\mathbf {k})=\text {det}(\mathbf {J})\text {det}\left(\mathbf {S}_{i}\right)\left(\hat {u}_{c}\left(\mathbf {S}_{i}R_{i}^{-1}\mathbf {k}\right)*_{\mathbf {k}}Y_{l}^{m}(\mathbf {k})e^{jφ(\mathbf {k})}\right)e^{j\mathbf {k}·μ_{i}}$$

(S40)

where*kis the convolution operator in the spatial frequency domain andYm(k)jφ(k)denotes the angular kernel, having the spherical harmonics function of degree l and order m as its amplitude. For simplicity, we consider an example Gaussian without rotation, trans-lation,scaling, and a basis of the first-degree and first-order, but incorporating these parameters and the extension to other basis are straightforward. The spatial and angular amplitude profile of an example Gaussian with a reasonable size, on the order of tens of microns, is shown in Fig. S7. Ideally,we want $\hat {u}_{\mathrm {SH}_{l}^{m}}(\mathbf {k})$ to have the angular emission profileYlm(k),while retaining the Gaussian amplitude profile of the originalu(x) from our Gaussian wave splat-ting. However,note that the convolution in the Fourier domain is equivalent to element-wise multiplication in the spatial domain.The amplitude ofYm(k)jφ(k)in the spatial domain (i.e., the amplitude of the Fourier transform of.Yl(k)jφ(k))highly depends on the phase profile φ(k). This task essentially boils down to achieving the spatio-angular light field profile l(x,k) from a coherent wavefront.

$$u(\mathbf {x})$$

û(k)

$$Y_{2}^{2}(\mathbf {k})$$


![](https://web-api.textin.com/ocr_image/external/4dae7a7946d4ec29.jpg)


![](https://web-api.textin.com/ocr_image/external/352039276652ea61.jpg)


![](https://web-api.textin.com/ocr_image/external/58c309c3155054f8.jpg)

Fig.S7. Visualization of Gaussians in spatial and Fourier domain. We visualize the Gaussians in spatial and Fourier domain.

It has been noted in the literature that a coherent wavefront can only represent a light field corresponding to rank-1 mutual intensity [8, 12,37]. Due to this constraint, one might not be able to perfectly achieve both the desired spatial and angular emission profiles simultaneously with a coherent wavefront modulated by a bandlimited SLM. However, it has been demonstrated that one can rely on partial coherence to achieve high-quality light field holograms with time-multiplexing [8,16]. Inspired by this work,we discuss a heuristic sampling strategy in a time-multiplexed setting to achieve the desired angular emission profile (e.g., the first-order SH basis) while preserving the desired spatial amplitude.

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 111. Publication date: August 2025. -->

<!-- Gaussian Wave Splatting for Computer-Generated Holography-Supplementary Material · 111:13 -->

naïve phase choice (coherent setting)

<!-- u(x) u(x)·F-1(Y22(k)) û(k) IF $\hat {u}_{\mathrm {SH}_{l}^{m}}(\mathbf {k})$ IF φ(k)=const. *4 Y22(k) -->
![](https://web-api.textin.com/ocr_image/external/78ad2b090c918e31.jpg)

**Partially coherent setting with random phase sampling**

<!-- u(x) $\sqrt {\left\langle \left|u(\mathbf {x})·\mathcal {F}^{-1}\left(Y_{2}^{2}(\mathbf {k})\right)\right|^{2}\right\rangle }$ φt(k)\;U(-π,π) û(k) IF Φ1 $\sqrt {\left\langle |\hat {u}_{\mathrm {SH}_{\ell }^{m}}(\mathbf {k})|^{2}\right\rangle _{t}}$ IF F ∴ *4 Y22(k) -->
![](https://web-api.textin.com/ocr_image/external/f7388fc871c582b7.jpg)

Fig. S8. The **effect** of **phase** **sampling** **and** **partial** **coherence** **for** **directional** **effects.** Here, we visualize a virtual setting where we have control over a very large angular support. On the left, we show that the naïve choice of phase for the angular kernel leads to very narrow support in the spatial domain, causing the wavefront to lose spatial information. On the right, we show the partially coherent setting, where we sample random phases to convolve the angular kernel with a Gaussian. The average intensity over time in the Fourier domain demonstrates that it achieves the desired angular spectrum while maintaining the Gaussian shape. Colormap denotes the normalized amplitude value.

For simplicity, we consider the unit Gaussian, and this problem can be formulated as finding a set of phase profiles{{φ(k)}1,⋯,T that achieve the desired splatted Gaussian amplitude profile u and angular emission profileYlmWhile this is an interesting direction for future exploration, we observe that random phase profiles sam-pled from the uniform distribution range of [-π,π] can achieve the desired spatial profile, as the time-averaged spatial amplitude of Fourier spectrum of these samples would be unity. Note that this is the classical choice of a fully random phase that mimics a diffuser,[19] which corresponds to the zeroth-order spherical har-monics in our setting. Fig. S8 shows that the spatial and angular amplitudes of $\hat {u}_{\mathrm {SH}_{l}^{m}}$  using this heuristic sampling, demonstrating that the time-averaged amplitude achieves a Gaussian in the spatial domain and a spherical harmonics basis in the angular domain.We use this strategy for Fig. 3 in the manuscript and its extended version in Fig. S24.

In this toy example, we compare occlusion handling methods for Gaussians. For all methods, we partially sample the pupil shape of a circle, translating it horizontally from -0.8 mm to 0.8 mm. This range covers the full exit pupil in this setting, with the pupil di-ameter being slightly smaller than the exit pupil. In Fig. S24, the first two columns show the results of the phase-matched RGBD method (first column) and our method with a single illumination wave(second column), which concentrates energy around the center of the exit pupil. Consequently, when pupil moves to near the edge of the eye box, the energy is filtered out. For RGBD and silhouette methods, since they require a hyperparameter (threshold) to define the depth map boundaries or the disk used to mask out waves from the rear, we test an extensive set of hyperparameters. The optimal hyperparameter would depend on the scene geometry. Notably,in all cases, the reconstruction using our method using multiple ref-erence illuminations (sampled from a random phase distribution in the Fourier domain with zero-order spherical harmonics emis-sion) is the closest to the target images geometrically rendered from different viewpoints.

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 111. Publication date: August 2025. -->

<!-- 111:30 · Choi, Chao et al. -->

## S5 Additional Experimental Results

### S5.1 Experimentally Captured Baseline Comparisons

We capture an extensive set of results of baseline methods and our Gaussian Wave Splatting algorithm applied to a wide variety of 3D scenes from the NeRF synthetic Blender [23] and Mip-NeRF 360dataset [3]. Aside from point-based methods and polygon-based method shown in the main paper, we additionally show dense point cloud (RGBD) results.

Experimentally captured baseline comparisons closely follow the trend of simulated experiments, as shown in Figs. S25 to S36. Point-based methods fail to accurately recosntruct the target content. Polygon-based methods cannot reconstruct sharp details due to per-face colors. RGBD holograms achieve decent image quality since the representation is generated exactly from ground truth RGB images and depth maps. However, ringing artifacts are present at depth discontinuities.

Our Gauissian Wave Splatting method, both exact and fast, achieve significant image quality improvements over existing primitives-based CGH baselines. GWS achieves sharp reconstruction in focused regions and synthesizes more natural blur in defocused regions and does not have pronounced ringing artifacts like RGBD),well matching the simulated results. Fast GWS exhibits slight contrast reduction compared to exact GWS, but overall image quality and 3D refocusing effects are retained and achieves30x speedup as described in the main paper.

### S5.2 Experimentally Captured 3D Focal Stacks of Novel Views

Aside from the “garden” scene shown in the main paper, we addition-ally capture 3D focal stacks of exact GWVS holograms generated from different novel views of the “kitchen” scene from the Mip-NeRF 360dataset and “materials” scene from the Blender dataset in Fig. S37and S38, respectively. GWS achieves accurate 3D refocusing effects at all novel views, demonstrating the robustness of our method to changing perspectives. Please refer to the supplemental videos for full novel view trajectory videos of optimized GWS holograms generated from different views of the underlying 2DGS models, as well as 3D focal stacks captured at selected frames.

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 111. Publication date: August 2025. -->

<!-- Gaussian Wave Splatting for Computer-Generated Holography-Supplementary Material · 111:45 -->

### S6 Polygon-based methods

In this section, we discuss how our Gaussian Wave Splatting method generalize well and are compatible with the pioneering works in polygon-based CGH.Here, we assume that we would transform their geometric parameters following our holographics pipeline, and discuss how their geometric parameters can be described in terms of the rotation matrix R, scaling matrix S, and translation μ in Gaussian Wave Splatting. For more background, we refer to the review papers and the well-curated textbook on these methods [19,25,35].

<!-- y4 Parallel coordinate yA Zo SLM- 上 yok ∵ ∵ k ∵ 3 z Z kδ 3 Plane wave Tilted local coordinate Polygon Pn -->
![](https://web-api.textin.com/ocr_image/external/0e3a85c70209795a.jpg)

<!-- y yc yo y0 . (1,1) Polygon Pn (1,0) $\underset {\mathrm {x}_{\mathrm {c}}}{}$ (0.0 (0,0) Xo -->
![](https://web-api.textin.com/ocr_image/external/771ac67e989c39cf.jpg)

Fig. S39. Illustration of three coordinate systems. The left figure is adapted from [19]. On the left, we show the canonical coordinatesxc=(xc,yc)and the tilted local coordinates (or object space)xo=(xo,yo),which lie on the same plane and are defined by a 2D affine transformation:xc=AxoOn the right, we show the parallel coordinate x and the tilted local coordinate, which are related by a rotational transformation and translation:xo=Rx+v1.

Unlike Gaussians whose angular spectrums are also elegantly Gaussians, the angular spectrums of polygons are more compli-cated. In classic fully analytic polygon-based CGH, the reference triangle is assumed to be in the canonical space with vertices at P={[0,0]\top,[1,0]\top,[1,1]\top}(see Fig. S39). Its angular spectrum can be derived as in [1,17,35]:

kx=ky=0≠0 $\hat {u}_{c}\left(k_{x},k_{y},k_{z}\right)=\left\{\begin{array}{l}\frac {1}{2},\\ \frac {1-e^{jky}}{k_{y}^{2}}+\frac {j}{k_{y}},\\ \frac {e^{jkx}-1}{k_{x}^{2}}-\frac {je^{jkx}}{k_{x}},\\ \frac {1-e^{jky}y}{k_{y}^{2}}-\frac {j}{k_{y}},\\ \frac {e^{jkx}x-1}{k_{x}k_{y}}+\frac {1-e^{j(k_{x}+k_{y})}}{k_{y}(k_{x}+k_{y})},\end{array}\right.$ {}iff+*0 (S41) ky≠0elsewhere,

Here, we assume our polygons are already in the hologram space after appropriate transformations, with vertices atV=[v1v2v3]∈R3×3Note that the tilted local coordinates in S39 is a jargon used in classic polygon-based CGH methods, and is the same as the object space used in our holographics pipeline.

We can also obtain the normal vector of the triangle primitive n from these vertices. A common practice in polygon-based methods is to have the first vertex v1 be at the origin of the object space, where the z-axis is parallel to the normal vector n. Thus, this is equivalent to having a translationμ=v1, and a rotation mnatrixR= Rx(θ)Ry(φ),withθ=tan-1(nx/nz)and $φ=\tan ^{-1}\left(\mathbf {n}_{y}/\sqrt {\mathbf {n}_{z}^{2}+\mathbf {n}_{x}^{2}}\right)$ where the subscript denotes the component of the vector or the axis of rotation. By applying these translation and rotation trans-formations, we move from hologram space to object space. There, we have three vertices atVo=[0,R(v2-v1),R(v3-v1)],whose third row is zero. Thus, we consider the upper2×2matrix asV0in the following for brevity. Then, we can map these vertices to the reference verticesPn with a 2D affine transform A that satis-fies $\left[\begin{array}{ll}1&1\\ 0&1\end{array}\right]=A\mathbf {V}_{o}$ . This corresponds to our 2D affine transform theorem in Eq. 8 in the manuscript. Thus, we can replace S in our equation with $A=\left[\begin{array}{ll}1&1\\ 0&1\end{array}\right]\mathbf {V}_{o}^{-1}$ 

In summary, we demonstrate how our formulation can encom-passes classic polygon-based methods by following their well-established practices. We implement these methods by simply dialing in the pa-rametersR,S,μ as described in this section in PyTorch for polygon-based CGH baselines following the same implementation details provided in Sec. S2.7. We also open-source the code for polygon-based CGH along with hsplat2.

2https://github.com/computational-imaging/hsplat




