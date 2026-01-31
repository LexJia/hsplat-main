PDF Download

<!-- Check for updates -->
![](https://web-api.textin.com/ocr_image/external/fa8097d2bde31d8f.jpg)

<!-- ACM DL DIGITAL LIBRARY -->
![](https://web-api.textin.com/ocr_image/external/c105c921bd9a429e.jpg)

<!-- (acm) -->
![](https://web-api.textin.com/ocr_image/external/9a3283a78bcdb90b.jpg)

**AssedSation for**

**Computing Machinery**

<!-- acm open&gt; -->
![](https://web-api.textin.com/ocr_image/external/38f65c0be0516973.jpg)


![](https://web-api.textin.com/ocr_image/external/013d174745db828c.jpg)

3731163.pdf

17 December 2025

Total Citations: 3

Total Downloads: 1137


![](https://web-api.textin.com/ocr_image/external/fe19dece547753bd.jpg)

Latest updates: https://dl.acmn.org/doi/10.1145/3731163

Published:01 August 2025

RESEARCH-ARTICLE

Citation in BibTeX format

# Gaussian Wave Splatting for Computer-Generated Holography

SUYEON CHOI,Stanford University, Stanford, CA, United States

BRIAN CHAO, Stanford University, Stanford,CA,United States

JACQUELINE YANG,Stanford University,Stanford, CA,United States

MANU GOPAKUMAR,Stanford University, Stanford, CA,United States

GORDON WETZSTEIN, Stanford University,Stanford, CA,United States

Open Access Support provided by:

Stanford University

<!-- ACM Transactions on Graphics (TOG), Volume 44, Issue 4 (August 2025) -->

<!-- https://doi.org/10.1145/3731163 -->

<!-- EISSN: 1557-7368 -->

## Gaussian Wave Splatting for Computer-Generated Holography

SUYEON CHOI*,Stanford University, USA

BRIAN CHAO*,Stanford University,USA

JACQUELINE YANG,Stanford University, USA

MANU GOPAKUMAR, Stanford University, USA

GORDON WETZSTEIN, Stanford University, USA

<!-- Multiview image captures Front focus Hologram Back focus Gaussian primitives ø Coherent illumination Gaussian-based scene representation Gaussian Wave Splatting Experimentally captured 3D hologram -->
![](https://web-api.textin.com/ocr_image/external/5e557852b54ddd43.jpg)

Fig. 1. Emerging Gaussian splatting techniques take a few casually captured photographs as input and output a Gaussian scene representation (left). Our Gaussian Wave Splatting approach turns these types of representations into holograms that can be directly displayed on emerging holographic displays (center). The color bar below the hologram denotes phase values of the phase-only hologram. Our Gaussian-based computer-generated holography algorithm reconstructs photorealistic 3D scenes with refocusing capabilities as seen in the experimentally captured results on the right.

State-of-the-art neural rendering methods optimize Gaussian scene represen-tations from a few photographs for novel-view synthesis. Building on these representations, we develop an efficient algorithm, dubbed Gaussian Wave Splatting, to turn these Gaussians into holograms. Unlike existing computer-generated holography (CGH) algorithms, Gaussian Wave Splatting supports accurate occlusions and view-dependent effects for photorealistic scenes by leveraging recent advances in neural rendering. Specifically, we derive a closed-form solution for a 2D Gaussian-to-hologram transform that sup-ports occlusions and alpha blending. Inspired by classic computer graphics techniques, we also derive an efficient approximation of the aforementioned process in the Fourier domain that is easily parallelizable and implement it using custom CUDA kernels. By integrating emerging neural rendering

*denotes equal contribution.

Authors' Contact Information:Suyeon Choi,suyeon@stanford.edu,Stanford University, USA; Brian Chao, brianchc@stanford.edu, Stanford University,USA; Jacqueline Yang, jyang01@stanford.edu, Stanford University, USA; Manu Gopakumar, manugopa@ stanford.edu, Stanford University, USA; Gordon Wetzstein, gordon.wetzstein@stanford. edu,Stanford University,USA.

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org.

© 2025 Copyright held by the owner/author(s). Publication rights licensed to ACM.

ACM 1557-7368/2025/8-ART57

https://doi.org/10.1145/3731163

pipelines with holographic display technology, our Gaussian-based CGH framework paves the way for next-generation holographic displays.

CCS Concepts**:·Computing methodologies → Computer** graphics;·Hardware→Emerging technologies.

Additional Key Words and Phrases: computational displays, holography, virtual reality, augmented reality, Gaussian spplatting, neural rendering

**ACM Reference Format:**

Suyeon Choi,Brian Chao, Jacqueline Yang, Manu Gopakumar, and Gor-don Wetzstein. 2025. Gaussian Wave Splatting for Computer-Generated Holography. ACM1 Trans. Graph. 44, 4, Article 57 (August 2025), 13 pages. https://doi.org/10.1145/3731163

### 1 Introduction

Holographic near-eye displays are a next-generation technology that offers unprecedented capabilities for smart eyewear. Direct con-trol over the phase or amplitude of a partially coherent light engine of a virtual or augmented reality (VR/AR) display unlocks unique abilities of correcting aberrations of downstream optics, correcting for a user's prescription, and displaying perceptually realistic fo-cus cues. Conventional emissive or amplitude-modulating displays require perfect (i.e., image-preserving) optics, which places many restrictions on combiner optics designs. The unique capabilities of holographic near-eye displays, on the other hand, enable “imper-fect" optical waveguides with ultra-compact VR/AR display form factors where the holographic light engine corrects for the imper-fections [Gopakumar et al. 2024; Jang et al. 2024; Kim et al. 2022; Maimone et al. 2017].

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 57. Publication date: August 2025. -->

<!-- 57:2· Choi,Chao et al. -->

All holographic displays require a computer-generated hologra-phy (CGH) algorithm to convert the target content (e.g., an image or a 3D scene) into the hologram that is shown on the spatial light modulator (SLM). Oftentimes, this is a phase retrieval problem for phase-only SLMs, and neural networks have been proposed to accel-erate this task (e.g., [Peng et al. 2020; Shi et al. 2021, 2022]).Existing CGH algorithms support a variety of different input data formats, including RGB images, RGB-D images with per-pixel depth infor-mation, meshes, or light fields [Chao et al. 2024; Choi et al. 2022; Gerchberg 1972; Matsushima and Nakahara 2009; Park 2017; Schif-fers et al. 2023; Wakunami et al. 2013; Zhang et al. 2017a].A major challenge for CGH algorithms, however, is that they are either ex-tremely slow and require input data that are not readily available (e.g., densely sampled light fields) or that they use input data which do not natively support view-dependent effects and occlusions (e.g., RGB-D) or photorealistic scenes (e.g.,meshes). Therefore, no exist-ing CGH algorithm offers photorealistic image quality at interactive frame rates with readily available content, such as a few casually captured images or a video of a real scene.

Neural rendering techniqques have recently enabled novel-view synthesis with photorealistic image quality using just a few images of a scene [Tewari et al. 2020, 2022]. Among the many proposals for neural scene representations, 3D Gaussians [Kerbl et al. 2023] have been established as the representation of choice for many ap-plications due to their computational efficiency, high image quality, interpretability, and robust optimization behavior.

The core contribution of our workis the development of an ef-ficient Gauissian-to-hologram transform, which we call Gaussian Wave Splatting (GWS), that inherits the benefits of ray-based Gauss-ian scene representations for wave-based holographic displays. We derive the exact analytical expression of a Gaussian-to-hologram transform that supports occlusions and view-dependent effects through a wave-based counterpart of the classic volume render-ing equation [Kajiya and Von Herzen 1984], which we call alpha wave blending. We provide an efficient CUDA implementation for a variant of our algorithm and demonstrate photorealistic holographic image quality in simulation and with experimental captures.

To summarize, our contributions include

·Derivation of an exact analytical solution for a Gaussian-to-hologram transform, dubbed Gaussian Wave Splatting.

·Designof a wave optics counterpart of the classic volume rendering equation, dubbed alpha wave blending.

·Efficient implementation of a GWS variant using custom CUDA kernels that achieves a 30x speedup.

·Validation using numerical simulations and experiments, demon-strating benefits over existing CGH algorithms.

Source code is available on our Github repository¹.

### 2 Related Work

Our work builds on recent progress in holographic displays [Chang et al. 2020; Javidi et al. 2021; Park 2017; Yaraş et al. 2010],but focuses

¹github.com/computational-imaging/hsplat

on developing a new CGH algorithm inspired by recent advances in neural scene representations and rendering. We review these methods in the following.

CGH Algorithms. CGH refers to an algorithm that converts a target scene into a 2D amplitude, phase, or complex field to be dis-played on an SLM, i.e., the hologram, which optically synthesizes the desired target intensity distribution. These algorithms have been developed to accommodate various types of scene representations. One of the classic algorithms is the point-based method [Chen and Wilkinson 2009a; Lucente 1993; Maimone et al. 2017], where the tar-get content is represented as a collection of points, each propagated to the SLM plane and digitally interfered with a reference wave.The propagation of all points toward the SLM is equivalent to a spatially varying convolution of a point cloud with a depth-dependent point spread function (PSF) and is computationally prohibitive. Moreover, point clouds require an excessive number of primitives to represent a scene with high fidelity and are inherently limited in their ability to model occlusions and view-dependent effects, although look-up table approaches and ray-based occlusion methods have been pro-posed to partially address these limitations [Chen and Wilkinson 2009a; Kim and Kim 2008; Lucente 1993; Shi et al. 2021].

To support view-dependent effects, polygon-based methods [Ahren-berg et al. 2008; Kim et al. 2008; Matsushima and Nakahara 2009; Mat-sushima et al. 2014, 2003] and holographic stereograms (HS) [Benton 1983; Halle et al. 1991; Kang et al. 2008; Padmanaban et al. 2019] have been proposed. Polygon-based methods convert a mesh into a complex-valued wavefront. However, the wavefront footprint of triangles varies with their orientation, position, and size, requiring substantial memory for look-up table approaches and these methods are often slow [Wang et al. 2021b]. Furthermore, numericaI stability issues often arise when calculating wavefronts of arbitrarily oriented triangles. Finally, these methods struggle to render highly detailed appearances unless an excessive number of tiny triangles are used. On the other hand, holographic stereograms encode densely sam-pled light fields into holograms and typically result in low image quality because of their heuristic choices of phase distributions of objects [Kang et al. 2016;Padmanaban et al. 2019].

Recent advances in machine learning have shown promise in tackling these challenges, either by accelerating the CGH algorithm using deep neural networks or by providing more numerically accu-rate procedures that can adapt to flexible target representations. Sev-eral works proposed using convolutional neural networks (CNNs) to approximate the spatially varying convolution, demonstrating real-time performance [Horisaki etal. 2021; Peng et al. 2020; Shi et al. 2021,2022;Yang et al. 2022]. While promising, these CNN-based methods rely on RGB, RGB-D, or layered-depth-image (LDI) inputs, which all suffer from depth discontinuity artifacts when render-ing from arbitrary viewpoints. Furthermore, such methods require re-training neural networks for different hardware configurations. Gradient-descent-based methods offer more flexibility,accepting custom loss functions and various targets such as RGB and RGB-D images, focal stacks, and light fields [Chakravarthula et al.2022, 2019;Choi et al. 2022, 2021; Gopakumar et al. 2024; Kavakli et al. 2023; Kuo et al. 2023; Peng et al. 2020; Zhang et al. 2017b]. Light field holograms generated via gradient descent [Chao et al. 2024;

<!-- ACM Trans.Graph., Vol. 44, No. 4, Article 57. Publication date: August 2025. -->

<!-- Gaussian Wave Splatting for Computer-Generated Holography ·57:3 -->

Table 1. Comparison of CGH algorithms w.r.t. efficiency and visual quality. We compare our GWS with the point-based method (PBM), convolutional neural network (CNN) methods using RGB, RGB-depth (RGB-D), and sto-chastic gradient descent-based (SGD) methods using focal stacks and light fields (LF), as well as the polygon-based method. Our approach uses readily available input data, such as a few photographs of a real scene,does not require pre-training any networks tied to a specific hardware configuration, and naturallysupports occlusions and view-dependent effects (VDEs).

<table border="1" ><tr>
<td rowspan="2">Methods</td>
<td colspan="3">Efficiency</td>
<td colspan="2">Visual quality</td>
</tr><tr>
<td>efficient inference</td>
<td>data<br>availability</td>
<td>pretraining required</td>
<td>VDE</td>
<td>photorealistic content</td>
</tr><tr>
<td>PBM [Chen and Wilkinson 2009a; Maimone et al.2017]</td>
<td></td>
<td></td>
<td></td>
<td>x</td>
<td></td>
</tr><tr>
<td>RGB-D,CNN [Peng et al. 2020;Shi et al.2021,2022]</td>
<td>✓</td>
<td></td>
<td>✓</td>
<td>△</td>
<td></td>
</tr><tr>
<td>focal stack, SGD [Choiet al.2022]</td>
<td>x</td>
<td>x</td>
<td>x</td>
<td>△</td>
<td>✓</td>
</tr><tr>
<td>LF[Choi et al. 2022;Kang et al. 2008;Padmanaban et al. 2019]</td>
<td>x</td>
<td>x</td>
<td>x</td>
<td>✓</td>
<td></td>
</tr><tr>
<td>Polygons [Kim et al. 2008;Matsushima et al.2003]</td>
<td>x</td>
<td></td>
<td>x</td>
<td></td>
<td>x</td>
</tr><tr>
<td>GWS (efficient)</td>
<td>△</td>
<td></td>
<td>x</td>
<td>△</td>
<td>✓</td>
</tr><tr>
<td>GWS (exact)</td>
<td>x</td>
<td></td>
<td>x</td>
<td></td>
<td></td>
</tr></table>

Choi et al. 2022; Kim et al. 2024; Schiffers et al. 2023], in particular, have shown great potential for reconstructing photorealistic con-tent with view-dependent effects, but increased rendering,memory, input/output (IO), and data streaming costs for light fields as well as their iterative nature make them impractical for real-time ap-plications. Moreover, densely sampled light fields are not readily available, so content has to be specifically curated in this format.

Our Gaussian Wave Splatting method inherits benefits of Gauss-ian scene representations, including photorealistic and 3D-consistent view synthesis and an explicit primitives-based representation, al-lowing for the generation of holograms that support accurate 3D effects. A comparison with existing CGH methods is shown in Tab. 1.

Neural Scene Reppresentations and Rendering. Recent advances in neural rendering [Tewari et al. 2022] have made great strides in im-proving the quality of 3D reconstruction and novel-view rendering. Neural rendering algorithms can be roughly classified by the under-lying 3D representation, ranging from point clouds [Aliev et al. 2019; Kopanas et al. 2021; Xu et al. 2022], voxels [Fridovich-Keil et al.2022; Hu et al. 2023; Sitzmann et al. 2019a; Yu et al. 2021], meshes [Bao et al.2022; Guo et al. 2023; Hu et al. 2021; Kato et al. 2018; Lombardi et al. 2018], to implicit representations using MLPs [Mildenhall et al. 2020; Müller et al. 2022; Sitzmann et al. 2020, 2019b]. However,it is non-trivial to convert these 3D representations to high-quality holograms for direct viewing on a 3D holographic display. Almost all of these 3D representations include neural networks, and thus an additional step of extracting RGB-D images,layered depth images (LDI), light fields, or meshes from these neural representations is required for CGH calculation. Among these converted explicit 3D representations, mesh representations retain the most 3D informa-tion since each primitive is continuously distributed in 3D space unlike the discrete depth partitioning in RGB-D or LDI represen-tations. However, mesh optimization and extraction processes are either deeply embedded in neural representation training [Hanocka et al. 2020; Tang et al. 2023] or are based on signed distance function optimization [Wang et al. 2021a; Yariv et al. 2021] and Marching Cubes [Lorensen and Cline 1987] or Poisson Surface Reconstruction [Kazhdan et al. 2006], which all require careful tuning to obtain decent quality meshes.

Recently, 3D Gaussian Splatting [Kerbl et al. 2023] (3DGS) has emerged as the state-of-the-art novel-view synthesis and 3D recon-struction technique. 3DGS achieves high image quality for novel-view synthesis, is fast to optimize and render, and leverages an explicit Gaussian primitive representation which makes the method suitabole for a wide variety of computer vision and graphics applica-tions. The absence of neural networks in the Gaussians represen-tation allows us to directly convert optimized Gaussians into 3D holograms without any preprocessing, eliminating possibilities of image fidelity loss throughout the conversion process. The highly parallelizable nature of splatting Gaussians [Kerbl et al. 2023] is also desirable for building efficient CGH algorithms, as we demonstrate with our novel wave splatting of Gaussians in the Fourier domain. Among the plethora of 3DGS variants [Chen and Wang 2024], 2DGS [Huang et al. 2024] is especially suitable for CGH because an angular spectrum-based analysis of waves is defined on planes, and since 2D Gaussians and meshes are both flat-primitive representations, CGH from 2D Gaussians can therefore greatly benefit from insights made by the pioneering research on polygon-based CGH.Hence, we use2DGS as our scene representation for CGH calculation.

### 3 Background on Gaussian Splatting

Gaussian-based scene representations have been shown to be ex-pressive and efficiently rendered via differentiable splatting. Our work builds on recent 2DGS methods [Huang et al. 2024], where a 2D or flat Gaussian is defined by its centerμ∈R3,two principal tangent vectorsu,v∈R3that control the orientation of the Gauss-ian, and two scaling factorssusv∈R that control the variance of the Gaussian.

To render the color of a pixel, the colors associated with each Gaussian are alpha-composited from front to back as

$$\mathbf {c}=\sum _{i=1}^{N}\mathbf {c}_{i}α_{i}\prod _{j=1}^{i-1}\left(1-α_{j}\right)\tag{1}$$

wherei is the index of the Gaussians,ci is the color of each Gaussian computed from the per-Gaussian spherical harmonic coefficients and viewing direction, and αii is the alpha value computed from the opacity Oi associated with each Gaussian and the standard Gaussian value Gi evaluated at the UV coordinateE (u,v)∈R2corresponding the pixel location in the local 2D Gaussian tangent plane as

$$α_{i}=\mathcal {G}_{i}(u,v)·o_{i}.\tag{2}$$

The attributes (center, rotation, scale, opacity,and spherical har-monic coefficients) of the Gaussians are optimized using gradient descent optimization with photometric losses between rendered and target images as described by Huang et al. [2024].

### 4 Wave Splatting

In this section, we develop a method to compute holograms that faithfully represent the 3D scene, given a collection of 2D Gaussians representing this scene. To encode the Gaussian primitives as in-terference patterns based on the theory of wave optics, we need to propagate the wavefront contribution of each Gaussian,namely u(x) ,in free space to the SLM plane. The optical propagation over a distance z can be described by a free-space wave propagation operatorP(·;z),such as the angular spectrum method [Goodman 2005; Matsushima and Shimobaba 2009]:

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 57. Publication date: August 2025. -->

<!-- 57:4· Choi,Chao et al. -->

$$\mathcal {P}(u(\mathbf {x});z)=\iint \mathcal {F}(u(\mathbf {x}))\mathcal {H}(\mathbf {k},z)e^{j\left(k_{x}x+k_{y}y\right)}dk_{x}dk_{y},\tag{3}$$

$\mathcal {H}(\mathbf {k},z)=\left\{\begin{array}{ll}e^{jk_{z}z},&\\ 0,&\end{array}\right.$ $\begin{array}{l}\text {if}\sqrt {k_{x}^{2}+k_{y}^{2}}<\frac {2\pi }{λ},\\ \text {otherwise,}\end{array},|\mathbf {k}|=\frac {2\pi }{λ}$  (4)

where λ is the wavelength,k=(kx,ky,kz)is the wave vector, and F(·) denotes the Fourier transform. Instead of integrating a radiance field along each ray, as in classic volumne rendering [Kajiya and Von Herzen 1984], in our wave-based setting, we splat the wavefront contributions of Gaussians onto a common plane that is orthogonal to the optical axis by simulating their wave propagation through the volume from front to back using alpha compositing. Note that this composition can be evaluated at any plane, such as the SLM wherez=0. Therefore, we obtain the composited complex-valued wavefront at the SLM, usLM,as

$$u_{\mathrm {SLM}}(\mathbf {x})=\sum _{i}^{N}\mathbf {c}_{i}o_{i}\mathcal {P}\left(u_{i}\left(\mathbf {x};z_{i}\right)T_{i}(\mathbf {x});-z_{i}\right),\tag{5}$$

$$T_{i}(\mathbf {x})=\prod _{j=1}^{i-1}\left(1-o_{j}\left|u_{j}\left(\mathbf {x};z_{j}\right)\right|\right)\tag{6}$$

whereui(x;zi)denotes the wavefront contribution of theithGauss-ian at depth zi (see next subsection, Eq. 10) and oi denotes the opacity of theiGaussian.Ti(x) is the accumulated transmittance along the wave propagation, from the first Gaussian to theihGauss-ian [Huang et al. 2024; Kerbl et al. 2023]. We refer to Eq. 5 as alpha wave blending. Our alpha wave blending technique inherits the ad-vantages of Gaussian splatting, including smooth falloffs for each object opacity (Eq. 2), to seamlessly merge the Gaussians for high-quality reconstruction. This formulation simplifies to the original ray-based alpha blending if we ignore the wave propagation opera-tor and the phase of all wavefronts (i.e.,.ui=Gi)

Previous polygon-based CGH methods, such as silhouette-based approaches [Matsushima et al. 2014], are inherently slow due to their recursive nature that involves repeatedly masking out the occluded field from the back with a binary aperture. Additionally, the use of binary apertures with translucency to emulate alpha blending [Matsushima 2020] results in artifacts, as we discuss and compare further in Sec. 5 (see Figs. 4 and 5). Our alpha wave blending technique, on the other hand, performs exact alpha blending like its ray-based counterpart, and is also compatible with silhouette-based methods for meshes with binary opacity.

In alpha wave blending, the wavefronts of arbitrarily oriented 2D Gaussians need to be accurately propagated to planes parallel to the SLM plane. One way to achieve this is to place each 2D Gaussian disk on its local tilted plane and propagate it to a parallel plane using tilted propagation, which translates to remapping the angular spectrum [Matsushima et al. 2003]. However, this approach is inherently slow as it requires performing a Fast Fourier Transform (FFT) for each primitive to compute the angular spectrum on the

<!-- viewpoint view transform, projective mapping, hologram transform model y transform ↑y world space SLM yc 9 Gi x=RiSixc+μi x xc hologram space canonical space -->
![](https://web-api.textin.com/ocr_image/external/d690b0896bfa2868.jpg)

<!-- yc ↑y ui(x;zi) ui(x) Plane wave SLM zc y1,y2 k Wrungmy′ z 5 ∴ canonical space 2D Gaussian Gi (object space lies on hologram the same plane) -space -->
![](https://web-api.textin.com/ocr_image/external/54552efdeb54f06b.jpg)

Fig.2. **Illustration of coordinate systems and Gaussian Wave Splat-**ting. Top: We take a set of optimized primitives from off-the-shelf neural rendering frameworks in world space and convert them into into hologram space through a sequence of coordinate transformations. Each Gaussian in hologram space is represented by its own affine transformation from canonical space. Bottom: In hologram space, GWS computes the analytical solution of the wavefront footprint at the SLM generated by a Gaussian wavefront-with arbitrary rotation and position-illuminated by a plane wave.

tilted plane. Additionally, it may introduce numerical errors due to the nonlinear remapping of Fourier coordinates [Zhang et al. 2022]. To overcome these limnitations, we derive a closed-form solution for the angular spectrum of arbitrary 2D Gaussian disks at the SLM plane (Sec.4.1).

To further speed up alpha wave blending, we develop an ap-proximated alpha blending model inspired by order-invariant opac-ity [McGuire and Bavoil 2013] in traditional computer graphics (Sec. 4.2). This approximated model can be efficiently parallelized in the Fourier domain, and we achieve a 30x speedup compared to naïve alpha wave blending using our custom CUDA CGH kernels.

### 4.1 Gaussian Wave Splatting

In this section, we derive the closed-form solution for the wave-front contribution of a 2D Gaussian to the SLM. To focus on the relationship between the 2D Gaussian's position, rotation, and the SLM plane, we assume that the SLM lies centered on the xy-plane. The position, rotation, and scale of the 2D Gaussian, discussed in the following section, are defined in this hologram space (see Fig. 2). To render holograms of the optimized 2DGS model defined in world space from any given viewpoint, we can simply rotate and project the 2D Gaussians with the corresponding view transform and pro-jective mapping as we would in the traditional graphics pipeline to transform the off-the-shelf Gaussians to the ray space [Zwicker et al. 2001].The Gaussians in ray space are sequentially transformed into hologram space, based on the hardware setup geometry, including the relative position between eyepiece, SLM, and the target volume, as illustrated in Fig. 2. We refer interested readers to the Supple-mentary Materials for the complete holographics pipeline used to render holograms from optimized Gaussian splatting models.

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 57. Publication date: August 2025. -->

<!-- Gaussian Wave Splatting for Computer-Generated Holography · 57:5 -->

To calculate the wavefront of theihGaussianui(x) in hologram space, we begin with a zero-mean, unit-variance standard Gauss-ian uc defined in the canonical spacexc=(xc,yc,zc=0).We note that Gaussians have the neat property for CGHs that their Fourier transform, $\hat {u}_{c},$ is also a zero-mean Gaussian

$$u_{c}\left(\mathbf {x}_{c}\right)=e^{-\frac {1}{2}\left(x_{c}^{2}+y_{c}^{2}\right)}\stackrel {\mathcal {F}}{\leftrightarrow }\hat {u}_{c}\left(\mathbf {k}_{c}\right)=2\pi e^{-2\pi ^{2}\mathbf {k}_{c}^{\mathrm {T}}\mathbf {k}_{c}}\tag{7}$$

From this canonical Gaussian, our Gaussian in hologram space is defined by its centerμi∈R3×1 and covariance matrixΣi= RiSiSiTRiT∈R3×3, which can be factorized into a scaling matrix Si∈R3×3and a rotation matrixRi=RxRyRz∈R3x3.Since we work with 2D Gaussian disks, we assume that the z-scales of all Gaussians are zero. With these parameters, any 2D Gaussian can be transformed from the canonical space to the hologram space asx=RiSixc+μi.We are interested in how such a Gaussian contributes to the SLM plane in hologram space (see Fig. 2),where they will be composited using alpha wave blending. To this end, we derive the closed-form solution for the angular spectrum of 2D Gaussian primitives $\hat {u}_{i}(\mathbf {k})$  in hologram space. Note that, while we proceed with the angular spectrum in the following equations, this is equivalent to transformations between wavefronts, which can also be obtained using the Fourier transform. First, we transform the wavefront in the canonical space to the object space, which lies on the same plane as the canonical space and is defined by a 2D affine transform using the scaling matrixxo=Sixc.From the affine theorem for two-dimensional Fourier transforms [Bracewell et al. 1993], we obtain the angular spectrum in object space $\hat {u}_{o}\left(\mathbf {k}_{o}\right)$ as

$$u_{o}\left(\mathbf {x}_{o}\right)=u_{c}\left(S_{i}^{-1}\mathbf {x}_{o}\right)\stackrel {\mathcal {F}}{\leftrightarrow }\hat {u}_{o}\left(\mathbf {k}_{o}\right)=\text {det}(\mathbf {S})\hat {u}_{c}\left(\left(\mathbf {S}_{i}^{-1}\right)^{-\mathrm {T}}\mathbf {k}_{o}\right)\tag{8}$$

Next,we propagate the wavefront in the object space to the holo-gram space, which is translated and tilted relative to the object space: x=Rix+μi.We observe that translation by μi in the spatial dlo-main is equivalent to applying a phase rampjk·μin the Fourier domain, as observed in Eq. 4. The propagation of wavefronts be-tween tilted planes can be described by the rotational transform of the wavefield [Matsushima et al. 2003]. The main insight behind this approach is that the wave vector also follows the same rota-tion, meaning a plane wave of wavenumber k in hologram space corresponds to a plane wave of wvavenumberRi-1in object space. Thus, the angular spectrum in hologram space can be obtained by remapping the angular spectrum in the local space,ko=Ri-1k:

$\hat {u}_{i}(\mathbf {k})=\text {det}(\mathbf {J})\text {det}\left(\mathbf {S}_{i}\right)\hat {u}_{c}$ (SiRi-1k)ejk·μi (9)

$$=2\pi \text {det}(\mathbf {J})\text {det}\left(\mathbf {S}_{i}\right)e^{-2\pi ^{2}\mathbf {k}^{\top }Σ_{i}\mathbf {k}}e^{j\mathbf {k}·μ_{i}}\tag{10}$$

$\text {Here,det}(\mathrm {J})=\frac {k_{o_{z}}}{k_{z}}$ is the Jacobian determinant of the transformation of Fourier coordinates. We dub Eq. 10 the Gaussian Wave Splatting equation, as it describes the exact angular spectrum of the splatted wavefront at the SLM plane. The wavefront profile at the SLM ui(x) can be obtained by applyingthe inverse Fourier transform to $\hat {u}_{i}(\mathbf {k})$ .Similarly, the wavefront profile at depthziui(x;zi),can be obtained by setting the depth z component in μi to zeroin Eq.10,if we want to apply the attenuation factor Ti before splatting the wavefront onto the SLM plane. Note that Eq. 9 is not limited to 2D Gaussians but can be generalized to any primitives that have a closed-form solution for the angular spectrum in canonical space [Ahrenberg et al. 2008; Kim et al. 2008].

This closed-form solution offers various benefits, including an efficient CUDA implementation in the Fourier domain as well as support for occlusions and view-dependent effects. Due to the band-width of the SLM, we assume all Gaussians are illuminated by a reference plane wave propagating in the direction of kr. This in-volves a shift in the angular spectrum bykin the Fourier domain.

### 4.2 Fast CUDA Implementation of Approximated Gauussian Wave Splatting using Order-Invariant Transparency

We can apply the Fourier transform to both sides of Eq. 5 and rewrite alpha wave blending in the Fourier domain:

$$\hat {u}_{\mathrm {SLM}}(\mathbf {k})=\sum _{i}^{N}\mathbf {c}_{i}o_{i}\mathcal {F}\left(u_{i}(\mathbf {x})T_{i}(\mathbf {x})\right)\mathcal {H}\left(\mathbf {k},-z_{i}\right)\quad =\sum _{i}^{N}\mathbf {c}_{i}o_{i}\left(\hat {u}_{i}(\mathbf {k})*\mathcal {F}\left(T_{i}(\mathbf {x})\right)\right)\mathcal {H}\left(\mathbf {k},-z_{i}\right),\tag{11}$$

where * denotes the convolution operator. The formulation of Eq. 11is equivalent to the Gaussian splatting volume rendering equation in the spatial domain defined in Eq. 1, the only difference being that Eq. 11 is defined for each frequency location k instead of pixellocation x. However,uinlike its spatial-domain counterpart, it is difficult to utilize per-pixel parallelization to speed up the calculation of Eq. 11due to the presence of a convolution, which cannot be efficiently calculated for each frequency location k. This is an inherent compu-tational challenge in CGH where a single pixel on a plane affects all pixels within its subhologram on other planes.

To fully utilize CUDA parallelization for real-time CGH calcula-tion, we design an approximated version of alpha wave blending to allow for efficient per-frequency parallelization. Specifically,we discard the transparency term,ii..Ti(x)≈1,in Eq..11 and therefore remove the costly convolution operation:

$$\hat {u}_{\mathrm {SLM}}(\mathbf {k})\approx \sum _{i}^{N}\mathbf {c}_{i}o_{i}\hat {u}_{i}(\mathbf {k})\mathcal {H}\left(\mathbf {k},-z_{i}\right)\tag{12}$$

It is now straightforward to parallelize the computation of this approximated CGH model since each term in Eq. 12 can be indepen-dently calculated per-frequency location k. Therefore, we implement

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 57. Publication date: August 2025. -->

<!-- 57:6· Choi,Chao et al. -->

Naïve OIT


![](https://web-api.textin.com/ocr_image/external/a00f7a498a1647a5.jpg)

OIT with view-dependent opacity


![](https://web-api.textin.com/ocr_image/external/329495212882a781.jpg)

<!-- α1(d1)=α2(d2) +d1 d2← -->
![](https://web-api.textin.com/ocr_image/external/87aa59ec99f08f7b.jpg)

<!-- α1(d1)≠α2(d2) d1 d2 -->
![](https://web-api.textin.com/ocr_image/external/0c2d8aa33a51490b.jpg)

Fig. 3. **Order-invariant transparency with view-dependent opacity.** We ablate novel-view synthesis of our 2DGS-OIT model using view-agnostic opacity (clamping opacity to (0,1) using a sigmoid function as in naive Gaussian splatting) and view-dependent opacity represented with spherical harmonics. The naïve OIT model suffers from severe color leakage or even complete disappearance of objects. Conversely, the OIT model with view-dependent opacity greatly mitigates such artifacts, achieving image quality comparable to 2DGS.

custom CUDA kernels to perform efficient CGHI calculation using this approximated alpha wave blending model.

The spatial-domain counterpart of Eq. 12 can be described as:

$$\mathbf {c}\approx \sum _{i=1}^{N}c_{i}α_{i}=\sum _{i=1}^{N}c_{i}\mathcal {G}_{i}o_{i}\tag{13}$$

where c is the final rendered pixel color,iαi,oi∈Rare the color, alpha, and opacity oftheithGaussian, respectively, and Gii is the splatted 2D Gaussian value evaluated at the location of the pixel cur-rently being rendered. Note that the transparency term is omitted compared to the original volume rendering equation (Eq. 1). Inter-estingly, this image formation model is known as order-invariant transparency (OIT) in traditional computer graphics [McGuire and Bavoil 2013], and is mainly designed for speeding up alpha com-positing operations. As the name suggests, OIT ignores the ordering of primitives, discards the front-to-back alpha compositing proce-dure in Eq. 1, and represents the final composited color simply as a weighted sum of the Gaussian colors and opacities.

Since this image formation model is different from the alpha com-positing model in 2DGS, we cannot directly apply the efficient alpha wave blending method to the optimized 2DGS models. Therefore, we replace the volume rendering equation (Eq. 1) used by 2DGS with Eq. 13, and refer to this 2DGS variant as 2DGS-OIT. We opti-mize 2DGS-OIT models for the efficient version of our alpha wave blending algorithm, implement custom CUDA kernels to perform forward and backward passes of Eq. 13, and integrate them with existing 2DGS libraries. Please refer to the supplemental materials for mathematical derivations and implementation details.

A problem with Eq. 13 is that, although easily parallelizable in the Fourier domain, the absence of ordering information among primitives prevents the Gaussian splatting model from accurately representing occlusion. This is illustrated in Fig. 3, where the ren-dered colors from two opposite viewpoints along the same line of sight are exactly the same, yet intuitively the rendered color from each viewpoint should be more similar to the color of the closer Gaussian. In order to re-introduce occlusion modeling and ordering information back to Eq. 13, we leverage view-dependent opacity by defining the opacity of each Gaussian as a set of spherical harmon-ics (SH) coefficientsoi∈RK:αi=Gi·SH(oi,d),where K is the number of SH coefficients, SH is the linear spherical harmonics op-erator andd∈R3is the viewing direction. This leads to significant improvements in 3D reconstruction quality, as shown in Fig. 3.

### 5 Experiments

#### 5.1 Implementation Details

Datasets and 3D Scene Representations. We create 3D holograms of selected scenes from the synthetic Blender dataset [Mildenhall et al. 2020] and the MipNeRF-360 dataset [Barron et al. 2022] using different 3D scene representations, including 2D Gaussians, meshes, and point clouds.

We use the open-source Gaussian splatting software library gsplat [Ye et al. 2024] to optimize naive 2DGS models used for our ex-act Gaussian Wave Splatting (Sec 4.1). Additionally, we implement custom kernels and integrate them into gsplat to optimize our 2DGS-OIT models for the fast variant of GWS (Sec 4.2).To flexibly control the final number of optimized Gaussians, we leverage the 3DGS-MCMC densification strategy [Kheradmand et al. 2024] and cap the maximum number of Gaussians.

To be able to apply polygon-based CGHI on meshes, the meshes are required to have per-face colors since it is unclear how to apply tex-ture mapping in polygon-based CGH. However, a disproportionate number of triangles is required to reconstruct detailed appearance when using per-face colors, therefore almost all high-quality mesh models do not use per-face colors and leverage texture mapping. Therefore, we start from optimized textured mesh models released by the NeRF2Mesh [Tang et al. 2023] authors and calculate per-face colors by averaging the per-vertex colors to acquire the textured meshes that are applicable for polygon-based CGH.

For point cloud representations, we used provided SfM points for the MipNeRF-360 scenes and points uniformly sampled on the NeRF2Mesh meshes for the Blender scenes.

Algorithm Implementations. We implement GWS and all base-line methods in PyTorch, and additionally implement fast GWS in CUDA. Since most prior primitive-based CGH methods lack reliable open-source reference implementations, one of the major goals of this pproject is to create a unified primitive-based CGH algorithms development framework that allows for hologram generation from the various 3D representations, such as point clouds, meshes, and Gaussian splats. To this end, we create the hsplat PyTorch library for primitive-based CGH. Please refer to the Supplementary Materi-als for pseudocode and implementation details.

Experimental Setup. To experimentally validate our algorithms, we build a holographic display benchtop prototype using a FISBA READYBeam™ Bio2 fiber-coupled module and a Holoeye PLUTO phase-only liquid crystal on silicon (LCoS) SLM. Color images are captured with separate exposures for each wavelength and com-bined in post-processing. In our setup, the depth range in hologram space is approximately 1cm, corresponding to a total depth range in

<!-- ACM Trans. Graph., Vol. 44, No.4, Article 57. Publication date: August 2025. -->

<!-- Gaussian Wave Splatting for Computer-Generated Holography·57:7 -->

Silhouitte-based method

Alpha wave blending

Naïve wave blending (Binary aperture) (Ours) Target rendering


![](https://web-api.textin.com/ocr_image/external/7871c55a6ae6e34d.jpg)


![](https://web-api.textin.com/ocr_image/external/60f36fb4659ca4d5.jpg)


![](https://web-api.textin.com/ocr_image/external/4b537f6c48fe9087.jpg)


![](https://web-api.textin.com/ocr_image/external/ebd70ae4bd7351f8.jpg)

Fig.4. Simulated comparisons on wavefront blending strategies. We ablate wavefront blending strategies to reconstruct a scene represented by a collection of Gaussians in simulation. Naïvely adding up all the Gaussians without considering occlusion leads to oversaturated colors (left). State-of-the-art occlusion handling techniques [Matsushima et al. 2014] employ a binary aperture to attenuate wavefront contributions from the rear based on the opacity of the front object, and do not appropriately handle smooth Gaussian falloffs and alpha blending (center left). Our alpha wave blending method (center right) performs exact alpha blending and faithfully reconstructs the 3D scene. On the right, we show the target image rendered with ray-based alpha blending

Table 2. **Quantitative performance of different CGH algorithms. We** evaluate the image quality of simulated holograms generated using different CGH methods in terms of PSNR (↑) / SSIM (↑) /LPIPS (↓). Our methods achieve 5-11dB PSNR improvement over baseline methods.

<table border="1" ><tr>
<td>Method-3D representation</td>
<td>Blender</td>
<td>Mip-NeRF 360</td>
</tr><tr>
<td>Chen and Wilkinson [2009b]-Point Cloud</td>
<td>18.34/0.77/0.20</td>
<td>9.45/0.074/0.70</td>
</tr><tr>
<td>Matsushima et al. [2014]-Mesh</td>
<td>20.79/0.81/0.18</td>
<td>15.77/0.27/0.65</td>
</tr><tr>
<td>Ours (fast)-Gaussians</td>
<td>26.55/0.92/0.10</td>
<td>20.70/0.59/0.42</td>
</tr><tr>
<td>Ours (exact)-Gaussians</td>
<td>27.30/0.91/0.11</td>
<td>22.37/0.58/0.40</td>
</tr></table>

view space from optical infinity to approximately 0.5m. To address hardware imperfections, we account for laser beam intensity varia-tions and perform spatially varying lookup table calibration [Choi et al. 2021; Shi et al. 2022]. We refer readers to the Supplementary Materials for details on the experimental setup and its calibration procedures.

Displaying GWS holograms with Phase-only SLMs. Our GWS algo-rithms compute a complex-valued hologram usLM, similar to other primitive-based methods. To encode the complex-valued wavefront splatted onto the SLM plane into a phase-only pattern, we use the double phase-amplitude coding method (DPAC) described in the literature [Hsueh and Sawchuk 1978; Maimone et al.2017].DPAC directly encodes a complex-valued wavefrontjφinto two phase values,P±=φ±cos-1and interlacesP+andP- like a checkerboard pattern [Maimone et al. 2017].

#### 5.2 Simulation and Experimental Results

Occlusion Handling. In Gaussian splatting, occlusion is handled via alpha compositing, and we evaluate occlusion handling for the wave counterpart in Fig. 4. The left column shows simulated recon-structions using holograms generated without occlusion handling, where all rear Gaussians contribute to the hologram. The second column presents results with a silhouette-based method emulating alpha blending [Matsushimma 2020], which attenuates rear wavefront contributions with a translucent mask of the front object. Our al-pha wave blending (third column) uniquely achieves accurate scene reconstruction from a collection of Gaussians, which is shown in the rightmost column.

Baseline Comparisons with Simulations and Experiments. We com-pare our exact GWS algorithm and our fast variant of GWS with various primitive-based CGH methods, including point-based meth-ods [Chen and Wilkinson 2009b] and polygon-based methods [Mat-sushima and Nakahara 2009; Matsushima et al. 2014]. Please refer to the supplemental materials for comparisons with a more extensive set of baselines.

We show experimentally captured 3D focal stacks of holograms generated from different 3D representations in Fig. 6. Point clouds are inherently sparse, thus visible holes are present in both the target rendering and the synthesized 3D hologram and the point sizes need to be heuristically tuned to achieve a merely passing image quality. Meshes with per-face colors lead to overly smooth colors and cannot reconstruct high-frequency details unless paired with a texture map or using a disproportionate number of primitives. However, texture mapping is infeasible in the context of polygon-based CGH and a large number of primitives leads to infeasible processing times. Our GWS method achieves superior 3D hologram quality with sharp reconstruction in focused regions as shown in the insets with colored borders. Furthermore, GWS delivers superior image quality despite using an equal or reduced number of geometric primitives compared to the mesh models.

We additionally show experimentally captured focal stacks of exact GWS holograms generated from various novel viewpoints of an optimized 2DGS model in Fig. 7. GWS achieves accurate refocus-ing effects at every viewpoint, demonstrating the robustness of our method.Please refer to the supplemental video for the full circular trajectory novel-view rendering and captured 3D focal stacks at each novel viewpoint. To generate the hologram for each individual frame, we transform the Gaussians into the hologram space using the view transform corresponding to each video frame, following the holographics pipeline described in the supplemental materials.

Finally,we report quantitative results of simulated baseline com-parisons in terms of various image quality metrics in Table 2.We evaluate the in-focus image quality by merging simulated focal stacks rendered from the generated holograms into an all-in-focus image using RGB-D masks computed from depth maps rendered from optimized 2DGS models, and compare this all-in-focus image with ground-truth images from the training dataset. Both the fast

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 57. Publication date: August 2025. -->

<!-- 57:8· Choi,Chao et al. -->

Table 3. Runtime comparison of primitive-based CGH. We report the runtime of other primitive-based algorithms and both variants of GWS. Since prior methods lack open-source implementations, we directly borrow the reported runtime from the corresponding papers, and evaluate GWS using the same target resolution and number of primitives specified in the papers. Given the same target hologram resolution and number of primitives, fast GWS achieves a runtime comparable to prior methods while greatly exceeding their image quality with a 30x speedup compared to exact GWS.

<table border="1" ><tr>
<td>Method</td>
<td>Resolution</td>
<td>Number of primitives</td>
<td>Runtime</td>
</tr><tr>
<td>Chen and Wilkinson [2009b]</td>
<td>1024×1280</td>
<td>15k points</td>
<td>2.47s</td>
</tr><tr>
<td>Matsushima et al. [2014]</td>
<td>2000×2000</td>
<td>15k triangles</td>
<td>13.5s</td>
</tr><tr>
<td rowspan="2">Ours(fast)</td>
<td>1024×1280</td>
<td>15k Gaussians</td>
<td>6.84s</td>
</tr><tr>
<td>2000×2000</td>
<td>15k Gaussians</td>
<td>18.06s</td>
</tr><tr>
<td rowspan="2">Ours(exact)</td>
<td>1024×1280</td>
<td>15k Gaussians</td>
<td>180s</td>
</tr><tr>
<td>2000×2000</td>
<td>15k Gaussians</td>
<td>470s</td>
</tr></table>

and exact version of our Gaussian Wave Splatting algorithm consis-tently outperform other primitive-based CGH algorithms in terms of all image quality metrics. Note that since Gaussian splatting uses a weighted photometric loss that prioritizes pixel-wise reconstruction (PSNR) over structural similarity and perceptual quality,fast GWS achieves slightly better performance in SSIM and LPIPS compared to exact GWS.

Exact and Fast Gaussian Wave Splatting. In the rightmost two columns of Fig. 6, we show experimentally captured focal stacks of holograms generated using our GWS algorithms. The experimen-tally captured results of the fast variant suffers from slight contrast reduction and background color leakage artifacts in some regions due to the lack of accurate order information among Gaussians, although these artifacts are already greatly mitigated with the view-dependent oopacities described in Section 4 as shown in the target rendering. The exact version achieves better results due to the ac-curate modeling of occlusions through alpha wave blending at the cost of longer CGH calculation time.

We show runtime comparisons of exact and fast GWS and prior primitive-based CGH methods in Table 3. Fast GWS achieves a nearly 30x speedup over exact GWS at the cost of a slight drop in image quality, and achieves a runtime comparable to prior methods while greatly exceeding their image quality. Please refer to the supplemental materials for a more detailed runtime analysis.

Partially Coherent GWS For View-Dependent Effects. Directional effects in primitive-based CGHs have primarily been discussed in the context of representing the reflectance distribution of sur-faces [Cuypers et al. 2012; Park 2017]. Pioneering work has at-tempted to control the angular emission profile using subtrian-gles [Kim et al. 2008] and appropriate phase profiles for them. Yeom et al. demonstrated that the desired reflectance distribution could be approximated as a convolution between the angular spectrum of the mesh and the angular distribution [Askari et al. 2017;Yeom and Park 2016]. In our general, partially coherent GWS formulation, Eq. 9 can be adapted as follows:

$$\hat {u}_{\mathrm {SH}_{l}^{m}}(\mathbf {k})=\text {det}(\mathbf {J})\text {det}\left(\mathbf {S}_{i}\right)\left(\hat {u}_{c}\left(\mathbf {S}_{i}R_{i}^{-1}\mathbf {k}\right)*_{\mathbf {k}}Y_{l}^{m}(\mathbf {k})e^{jφ(\mathbf {k})}\right)e^{j\mathbf {k}·μ_{i}}\tag{14}$$

<!-- RGB-D Silhouette-based Ours Target (no occlusion handling) (masking) (masking) (alpha wave blending) (geometric rendering) Left view Center view Right view -->
![](https://web-api.textin.com/ocr_image/external/8ad29d83d254d025.jpg)

Fig. 5. Simulated comparisons on parallax. RGB-D data lacks infor-mation about objects behind occluders, resulting in blank regions when viewed from other viewpoints. The silhouette-based method [Matsushima et al. 2014], designed for binary apertures, masks the wavefronts from the rear, leading to inaccurate wavefront masking and blending of continuous Gaussian profiles. Our alpha wave blending method effectively handles the occlusion of Gaussians, naturally blends them according to their smooth falloffs from all viewpoints, and best matches the target shown on the right.

where *k is the convolution operator in the spatial frequency domain andYm()jφ()denotes the angular kernel, having the spherical harmonics function Ylmof degree l and order mas its amplitude.

Importantly, the phase profile of this kernelφ(k) plays a crucial role as it might affect the intensity profile in the spatial domain, and the degree of freedom to represent arbitrary spatio-angular light field is inherently limited by the rank-1 constraint of coherent wavefronts [Zhang 2011]. To address this, one can rely on partial coherence, expecting the average of the amplitude of the kernel to be unity in the spatial domain to keep the amplitude profile of our Gaussians. To achieve this, we sample multiple phases forφ(k) from a uniform distribution in the range [-π,π].Please refer to the Supplementary Materials for more details.

In Fig.5, we compare various CGH methods based on the parallax effects observed from different viewpoints. To this end, we generate partially coherent wavefronts using 24 frames for a toy scene, in which a red Gaussian is located at the zero-disparity plane and a blue Gaussian is positioned 2 cm behind it. As the viewpoint shifts from right to left, the blue Gaussian moves as expected, and our alpha wave blending, shown in the third column, faithfully repre-sents the desirable occlusion effects corresponding to the viewpoints. The previous state-of-the-art occlusion handling technique,i.e.,the silhouette-based method [Matsushima et al. 2014], and the basic point-based method using RGB-D [Shi et al. 2021], fail to model the occlusions for Gaussians due to incorrect masking or incomplete scene representation. Our method is the only one that takes con-tinuous falloffs into account, uniquely reconstructing the blended purple color in the overlapped region (right view), whereas other binary-mask-based methods, or data representations which do not support alpha maps, cannot represent such blends. Both baselines require a heuristic threshold to discretize the depth map or mask the Gaussian [Chen and Wilkinson 2009b], which we set to 0.1. In contrast, our alpha wave blending eliminates the need for such hyperparameter tuning while accurately alpha blending Gaussians from all perspectives.

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 57. Publication date: August 2025. -->

<!-- Gaussian Wave Splatting for Computer-Generated Holography ·57:9 -->

### 6 Discussion

In summary, we develop CGH algorithms that encode Gaussian-based scene representations into holograms. To this end, we derive an alpha wave blending formulation as well as analytical expressions that map Gaussian primitives to a complex-valued wavefronts. Un-like conventional Gaussian splatting, where the rendered image can be rasterized per pixel, the wvave nature of holographic rendering in-creases computational cost, because each SLM pixel is affected by an extended sub-hologram region on another, parallel plane. However, we observe that our analytical expression can be efficiently imple-mented per frequency in the Fourier domain and implement custom CUDA kernels that accelerate this process, achieving a 30x speedup. We validate our framework through simulations and experiments, demonstrating photorealistic image quality using off-the-shelf and widely used novel-view synthesis datasets.

Limitations and Future Work. Our work is a first step towards seamlessly connecting emerging neural graphics pipelines to CGH algorithms, leaving many exciting future directions to be explored.

First, our work focuses on encoding a collection of Gaussians into a complex wavefront while placing less emphasis on the phase distri-bution of the Gaussians, which governs defocus behavior. As a result, our method, except Fig. 5, only ensures correct in-focus imagery, exhibiting unnatural defocus blur and a limited eyebox. In contrast, random-phase holograms can maximize the bandwidth utilization of the SLM and have been demonstrated to achieve accurate occlusion and parallax, synthesize natural defocus blur, reduce the depth of field, and enlarge the eyebox [Amako et al. 1995; Lohmann and Paris 1967; Yoo et al. 2021]. Extending GWS to generate random-phase holograms is therefore an interesting future direction. We note that DPAC typically provides good image quality for smooth-phase holo-grams with certain filtering in the Fourier domain. Thus, alternative phase encoding methods, such as a learned phase encoder [Peng et al. 2020] that accounts for optical setup imperfections, or a gradient-descent-based method to encode complex GWS wavefronts into a phase-only pattern, need to be developed to potentially improve image quality, bandwidth utilization, and compactness [Chen et al. 2021; Gopakumar et a1.2021].

Next, although our CUDA implementation demonstrates a signif-icant speedup over a naïve implementation, it does not yet achieve real-time hologramn generation. Incorporating priors from closed-form solutions of other CGH methods could further accelerate run-times [Im et al. 2015; Wang et al. 2023], for example, by reducing the region of interest for propagation [Matsushima et al. 2014]or by developing efficient CUDA implementations that directly han-dle non-localized convolutions in the Fourier domain. Furthermore, integrating neural networks [Shi et al. 2021], leveraging custom hardware [Makowski et a1l. 2022; Yamamoto et al. 2022], or design-ing end-to-end holographic camera systems [Wang et al. 2024; Yu et al. 2023] could also facilitate real-time CGH.

Finally, our current holographic display hardware supports only a limited étendue due to the small diffraction angle of the SLM [Kuo et al. 2020]. This limitation motivates our current approximation of view-dependent effects using only the zeroth order of spherical harmonics. Demonstrating higher-order spherical harmonics with partially coherent, étendue-expanded hardware systems represents another exciting direction for future work.

Conclusion. By integrating emerging neural rendering techniques with holographic display technology, our algorithms pave the way toward efficient holographic rendering with photorealistic content.

### Acknowledgments

We thank Seung-Woo Nam and Gun-Yeal Lee for fruitful discussions. Brian Chao and Jacqueline Yang are supported by Stanford Graduate Fellowships and the NSF Graduate Research Fellowship Program (GRFP). We also thank EssilorLuxottica and Meta for their support.

### References

Lukas Ahrenberg, Philip Benzie, Marcus Magnor, and John Watson. 2008. Computer gen-erated holograms from three dimensional meshes using an analytic light transport model. Applied optics 47, 10 (2008), 1567-1574.

K. Aliev, A. Sevastopolsky, M. Kolos, D. Ulyanov, and V. Lempitsky. 2019. Neural Point-Based Graphics. arXiv:1906.08240 arXiv preprint.

Jun Amako, Hirotsuna Miura, and Tomio Sonehara. 1995. Speckle-noise reduction on kinoform reconstruction using a phase-only spatial light modulator. Applied optics 34,17(1995),3165-3171.

Mehdi Askari, Seong-Bok Kim,Kwang-Soo Shin, Seok-Bum Ko, Sang-Hoo Kim, Dae-Youl Park,Yeon-Gyeong Ju, and Jae-Hyeung Park. 2017. Occlusion handling using angular spectrum convolution in fully analytical mesh based computer generated hologram. Optics Express 25,21 (2017),25867-25878.

Chong Bao, Bangbang Yang, Zeng Junyi, Bao Hujun, Zhang Yinda,Cui Zhaopeng, and Zhang Guofeng. 2022. NeuMesh: Learning Disentangled Neural Mesh-Based Implicit FieId for Geometry and Texture Editing. In ECCV.

Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan, and Peter Hedman. 2022. Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields. In CVPR.

Stephen A Benton. 1983. Survey of holographic stereograms. In Processing and Display of Three-Dimensional Data, Vol. 367. SPIE, 15-19.

R. N. Bracewell, K.-Y. Chang, A. K. Jha, and Y.-H. Wang. 1993. Affine theorem for two-dimensional Fourier transform. Electronics Letters 29, 3 (1993), 304-304.

Praneeth Chakravarthula, Seung-Hwan Baek, Florian Schiffers, EthanTseng,Grace Kuo,Andrew Maimone, Nathan Matsuda, Oliver Cossairt, Douglas Lanman, and Felix Heide.2022. Pupil-aware Holography. ACM Transactions on Graphics (TOG) 41,6,Article 212(2022).

Praneeth Chakravarthula, Yifan Peng, Joel Kollin, Henry Fuchs, and Felix Heide. 2019. Wirtinger holography for near-eye displays. ACM Transactions on Graphics (TOG) 38,6(2019),1-13.

Chenliang Chang, Kiseung Bang, Gordon Wetzstein, Byoungho Lee, and Liang Gao. 2020.Toward the next-generation VR/AR optics: a review of holographic near-eye displays from a human-centric perspective. Optica 7, 11 (2020),1563-1578.

Brian Chao, Manu Gopakumar, Suyeon Choi, Jonghyun Kim, Liang Shi, and Gordon Wetzstein. 2024. Large Étendue 3D Holographic Display with Content-adaptive Dynamic Fourier Modulation. In SIGGRAPH Asia 2024 Conference Papers.1-12.

Chun Chen, Byounghyo Lee, Nan-Nan Li, Minseok Chae, Di Wang, Qiong-Hua Wang, and Byoungho Lee. 2021.Multi-depth hologram generation using stochastic gradient descent algorithm with complex loss function. Opt. Express 29, 10 (May 2021), 15089-15103. doi:10.1364/OE.425077

Guikun Chen and Wenguan Wang. 2024. A survey on 3d gaussian splatting. arXiv preprint arXiv:2401.03890 (2024).

Rick H.-Y. Chen and Timothy D Wilkinson. 2009a. Computer generated hologram from point cloud using graphics processor. Applied optics 48, 36 (2009),6841-6850.

Rick H.-Y. Chen and Timothy D WWilkinson. 2009b. Computer generated hologram with geometric occlusion using GPU-accelerated depth buffer rasterization for three-dimensional display. Applied optics 48, 21 (2009), 4246-4255.

Suyeon Choi, Manu Gopakumar, Yifan Peng, Jonghyun Kim, Matthew O'Toole, and Gordon Wetzstein. 2022. Time-multiplexed neural holography: a flexible frame-work for holographic near-eye displays with fast heavily-quantized spatial light modulators. In ACM SIGGRAPH 2022 Conference Proceedings.1-9.

Suyeon Choi, Manu Gopakumar, Yifan Peng, Jonghyun Kim, and Gordon Wetzstein. 2021. Neural 3d holography: Learning accurate wave propagation models for 3d holographic virtual and augmented reality displays. ACM Transactions on Graphics (TOG)40,6(2021),1-12.

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 57. Publication date: August 2025. -->

<!-- 57:10 · Choi,Chao et al. -->

Tom Cuypers, Tom Haber, Philippe Bekaert, Se Baek Oh, and Ramesh Raskar. 2012. Reflectance model for diffraction. ACM Transactions on Graphics (TOG) 31,5(2012), 1-11.

Sara Fridovich-Keil, Alex Yu, Matthew Tancik, Qinhong Chen, Benjamin Recht, and Angjoo Kanazawa.2022. Plenoxels: Radiance Fields without Neural NNetworks.In CVPR.

Ralph W Gerchberg. 1972. A practical algorithm for the determination of plane from image and diffraction pictures. Optik 35,2(1972),237-246.

Joseph W Goodman. 2005. Introduction to Fourier optics. Roberts and Company pub-lishers.

Manu Gopakumar, Jonghyun Kim, Suyeon Choi, Yifan Peng, and Gordon Wetzstein. 2021. Unfiltered holography: optimizing high diffraction orders without optical filteringfor compact holographic displays. Opt. Lett. 46, 23 (Dec 2021),5822-5825. doi:10.1364/OL.442851

Manu Gopakumar, Gun-Yeal Lee, Suyeon Choi,Brian Chao, Yifan Peng, Jonghyun Kim, and Gordon Wetzstein. 2024. Full-colour 3D holographic augmented-reality displays with metasurface waveguides. Nature (2024), 1-7.

Yuan-Chen Guo,Yan-Pei Cao, Chen Wang, Yu He, Ying Shan, and Song-Hai Zhang. 2023.VMesh: Hybrid Volume-Mesh Representation for Efficient View Synthesis. In SIGGRAPH Asia.

Michael W Halle, Stephen A Benton, Michael A Klug, and John S Underkoffler. 1991. Ul-tragram: a generalized holographic stereogram. In Practical Holography V, Vol. 1461. SPIE,142-155.

Rana Hanocka, Gal Metzer, Raja Giryes, and Daniel Cohen-Or. 2020. Point2Mesh:a self-prior for Deformable Meshes. ACM TOG 39,4(Aug 2020).

Ryoichi Horisaki,Yohei Nishizaki, Katsuhisa Kitaguchi, Mamoru Saito, and Jun Tanida. 2021.Three-dimensional deeply generated holography. Applied optics 60,4(2021), A323-A328.

Chung-Kai Hsueh and Alexander A Sawchuk. 1978. Computer-generated double-phase holograms. Applied optics 17,24 (1978), 3874-3883.

Dongting Hu, Zhenkai Zhang, Tingbo Hou, Tongliang Liu,Huan Fu, and Mingming Gong. 2023. Multiscale representation for real-time anti-aliasing neural rendering. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 17772-17783.

Ronghang Hu, Nikhila Ravi, Alexander C. Berg, and Deepak Pathak.2021.Worldsheet: Wrapping the World ina 3D Sheet for View Synthesis from a Single Image. In ICCV.

Binbin Huang, Zehao Yu, Anpei Chen, Andreas Geiger, and Shenghua Gao. 2024. 2d gaussian splatting for geometrically accurate radiance fields. In ACM SIGGRAPH 2024 Conference Papers. 1-11.

Dajeong Im, Jaebumn Cho, Joonku Hahn, Byoungho Lee, and Hwi Kim. 2015. Accelerated synathesis algorithm of polygon computer-generated holograms. Optics Express 23, 3(2015),2863-2871.

Changwon Jang, Kiseung Bang, Minseok Chae, Byoungho Lee, and Douglas Lanman. 2024. Waveguide holography for 3D augmented reality glasses. Nature Communica-tions 15,1(2024),66.

Bahram Javidi, Artur Carnicer, Arun Anand, George Barbastathis, Wen Chen, Pietro Ferraro,JW Goodman, Ryoichi Horisaki, Kedar Khare, Malgorzata Kujawinska, et al. 2021.Roadmap on digital holography. Optics Express 29, 22 (2021), 35078-35118.

James T Kajiya and Brian P Von Herzen. 1984. Ray tracing volume densities. ACM SIGGRAPH computer graphics 18, 3 (1984), 165-174.

Hoonjong Kang, Elena Stoykova, and Hiroshi Yoshikawa. 2016. Fast phase-added stereogram algorithm for generation of photorealistic 3D content. Applied optics 55, 3(2016),A135-A143.

Hoonjong Kang, Takeshi Yamaguchi, and Hiroshi Yoshikawa. 2008. Accurate phase-added stereogram to improve the coherent stereogram. Applied optics 47, 19 (2008), D44-D54.

Hiroharu Kato,Yoshitaka Ushiku, and Tatsuya Harada. 2018. Neural 3d mesh renderer. In Proceedings of the IEEE conference on computer vision and pattern recognition. 3907-3916.

Koray Kavakli, Yuta Itoh, Hakan Urey, and Kaan Akşit. 2023. Realistic defocus blur for multiplane computer-generated holography.In 2023 IEEE Conference Virtual Reality and 3D User Interfaces (VR). IEEE, 418-426.

Michael Kazhdan, Matthew Bolitho, and Hugues Hoppe. 2006. Poisson Surface Recon-struction. In SGP.

Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis. 2023. 3D Gaussian Splatting for Real-Time Radiance Field Rendering. ACM TOG 42,4(July 2023).

Shakiba Kheradmand, Daniel Rebain, Gopal Sharma, Weiwei Sun, Yang-Che Tseng, Hossam Isack, Abhishek Kar, Andrea Tagliasacchi, and Kwang Moo Yi. 2024.3D Gaussian Splatting as Markov Chain Monte Carlo. In NeurIPS.

Dongyeon Kim,Seung-Woo Nam, Suyeon Choi, Jong-Mo Seo,Gordon Wetzstein, and Yoonchan Jeong.2024. Holographic parallax improves 3D perceptual realism. ACM Transactions on Graphics (TOG) 43, 4(2024),1-13.

Hwi Kim,Joonku Hahn, and Byoungho Lee. 2008. Mathematical modeling of triangle-mesh-modeled three-dimensional surface objects for digital holography.Applied optics 47, 19 (2008),D117-D127.

Jonghyun Kim, Manu Gopakumar, Suyeon Choi, Yifan Peng,Ward Lopes, and Gordon Wetzstein. 2022. Holographic Glasses for Virtual Reality. In ACM SIGGRAPH 2022Conference Proceedings (Vancouver, BC, Canada) (SIGGRAPH '22).Association for Computing Machinery, New York, NY, USA, Article 33, 9 pages. doi:10.1145/3528233. 3530739

Seung-Cheol Kim and Eun-Soo Kim. 2008. Effective generation of digital holograms of three-dimensional objects using a novel look-up table method. Applied Optics 47, 19(2008),D55-D62.

Georgios Kopanas, Julien Philip, Thomas Leimkühler, and George Drettakis. 2021. Point-Based Neural Rendering with Per-View Optimization. CGF 40, 4 (June 2021). http://www-sop.inria.fr/reves/Basilic/2021/KPLD21

Grace Kuo, Florian Schiffers, Douglas Lanman, Oliver Cossairt, and Nathan Matsuda. 2023. Multisource holography. ACM Transactions on Graphics (TOG) 42,6 (2023), 1-14.

Grace Kuo, Laura Waller, Ren Ng, and Andrew Maimone. 2020. High resolution étendue expansion for holographic displays. ACM Transactions on Graphics (TOG) 39,4(2020),66-1.

Adoph W Lohmann and DP Paris. 1967. Binary Fraunhofer holograms, generated by computer. Applied optics 6,10(1967),1739-1748.

Stephen Lombardi, Jason Saragih, Tomas Simon, and Yaser Sheikh. 2018. Deep Appear-ance Models for Face Rendering. ACM TOG 37, 4 (July 2018).

William E. Lorensen and Harvey E. Cline. 1987. Marching cubes: A High Resolution 3D Surface Construction Algorithm. In ACM SIGGRAPH.

Mark E Lucente. 1993. Interactive computation of holograms using a look-up table. Journal of Electronic Imaging 2, 1 (1993),28-34.

Andrew Maimone, Andreas Georgiou, and Joel S Kollin.2017.Holographic near-eye displays for virtual and augmented reality. ACM Transactions on Graphics (Tog) 36, 4(2017),1-16.

Michal Mlakowski, Jaroslaw Bomba, Antoni Frej, Mateusz Kolodziejczyk, Maciej Sypek, Tomoyoshi Shimobaba, Tomoyoshi Ito, Andrei Kirilyuk, and Andrzej Stupakiewicz. 2022.Dynamic complex opto-magnetic holography. Nature Communications 13,1(2022),7286.

Kyoji Matsushima. 2020. Introduction to Computer Holography: Creating Computer-Generated Holograms as the Ultimate 3D Image. Springer Nature.

Kyoji Matsushima and Sumio Nakahara. 2009. Extremely high-definition full-parallax computer-generated hologram created by the polygon-based method. Applied optics 48,34(2009),H54-H63.

Kyoji Matsushima, Masaki Nakamura, and Sumio Nakahara. 2014. Silhouette method for hidden surface removal in computer holography and its acceleration using the switch-back technique. Optics express 22, 20 (2014),24450-24465.

Kyoji Matsushima, Hagen Schimmel, and Frank Wyrowski. 2003. Fast calculation method for optical diffraction on tilted planes by use of the angular spectrum of plane waves. JOSA A 20,9 (2003),1755-1762.

Kyoji Matsushima and Tomoyoshi Shimobaba. 2009. Band-limited angular spectrum method for numerical simulation of free-space propagation in far and near fields. Optics express 17,22 (2009), 19662-19673.

Morgan McGuire and Louis Bavoi1. 2013. Weighted Blended Order-Independent trans-parency. Journal of Computer Graphics Techniques 2, 4 (2013).

Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ra-mamoorthi,and RRen Ng. 2020. NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. In ECCV.

Thomas Müller, Alex Evans, Christoph Schied, and Alexander Keller. 2022. Instant Neural Graphics Primitives wvith a Multiresolution Hash Encoding. ACM TOG 41, 4(July 2022).

Nitish Padmanaban, Yifan Peng, and Gordon Wetzstein.2019.Holographic near-eye displays based on overlap-add stereograms. ACM Transactions on Graphics (TOG) 38,6(2019),1-13.

Jae-Hyeung Park.2017. Recent progress in computer-generated holography for three-dimensional scenes. Journal of Information Display 18, 1 (2017),1-12.

Yifan Peng, Suyeon Choi, Nitish Padmanaban, and Gordon Wetzstein.2020. Neural holography with camera-in-the-loop training. ACMM Transactions on Graphics (TOG) 39,6(2020),1-14.

Florian Schiffers, Praneeth Chakravarthula, Nathan Matsuda, Grace Kuo, Ethan Tseng, Douglas Lanman, Felix Heide, and Oliver Cossairt. 2023. Stochastic light field holography. In 2023 IEEE International Conference on Computational Photography (ICCP).IEEE,1-12.

Liang Shi, Beichen Li, Changil Kim, Petr Kellnhofer, and Wojciech Matusik. 2021. Towards real-time photorealistic 3D holography with deep neural networks. Nature 591,7849(2021),234-239.

Liang Shi,Beichen Li, and Wojciech Matusik. 2022. End-to-end learning of 3d phase-only holograms for holographic display. Light: Science & Applications 11, 1 (2022), 247.

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 57. Publication date: August 2025. -->

<!-- Gaussian Wave Splatting for Computer-Generated Holography ·57:11 -->

Vincent Sitzmann, Julien Martel, Alexander Bergman, David Lindell, and Gordon Wetzstein. 2020. Implicit neural representations with periodic activation functions. Advances in neural information processing systems 33 (2020), 7462-7473.

Vincent Sitzmann, Justus Thies, Felix Heide, Matthias Nießner, Gordon Wetzstein,and Michael Zollhofer. 2019a. Deepvoxels: Learning persistent 3d feature embeddings. In Proceedings of the IEEE/CVFConference on Computer Vision and Pattern Recognition. 2437-2446.

Vincent Sitzmann,Michael Zollhöfer, and Gordon Wetzstein. 2019b. Scene Representa-tion Networks: Continuous 3D-Structure-Aware Neural Scene Representations. In NeurIPS.

Jiaxiang Tang, Hang Zhou, Xiaokang Chen, Tianshu Hu, Errui Ding,Jingdong Wang, and Gang Zeng. 2023. Delicate Textured Mesh Recovery from NeRF via Adaptive Surface Refinement. In ICCV.

Ayush Tewari, Ohad Fried, Justus Thies, Vincent Sitzmann, Stephen Lombardi, Kalyan Sunkavalli, Ricardo Martin-Brualla, Tomas Simon, Jason Saragih, Matthias Nießner, et al. 2020. State of the art on neural rendering. In Computer Graphics Forum, Vol.39. Wiley Online Library, 701-727.

Ayush Tewari, Justus Thies, Ben Mildenhall, Pratul Srinivasan, Edgar Tretschk,Wang Yifan,Christoph Lassner, Vincent Sitzmann, Ricardo Martin-Brualla, Stephen Lom-bardi, et al. 2022. Advances in neural rendering. In Computer Graphics Forum, Vol. 41. Wiley Online Library,703-735.

Koki Wakunami, Hiroaki Yamashita, and Masahiro Yamaguchi. 2013.Occlusion culling for computer generated hologram based on ray-wavefront conversion. Optics express 21,19(2013),21811-21822.

Di Wang, Zhao-Song Li, Yi Zheng, You-Ran Zhao, Chao Liu,Jin-Bo Xu,Yi-Wei Zheng, Qian Huang,Chen-Liang Chang,Da-Wei Zhang, et al. 2024. Liquid lens based holo-graphic camera for real 3D scene hologram acquisition using end-to-end physical model-driven network. Light: Science & Applications 13, 1(2024),62.

Fan Wang,Tomoyoshi Ito, and Tomoyoshi Shimobaba. 2023. High-speed rendering pipeline for polygon-based holograms. Photonics Research 11, 2 (2023),313-328.

Fan Wang, Tomoyoshi Shimobaba, Yaping Zhang, Takashi Kakue, and Tomoyoshi Ito. 2021b. Acceleration of polygon-based computer-generated holograms using look-up tables and reduction of the table size via principal component analysis.Optics Express 29, 22 (2021),35442-35455.

Peng Wang, Lingjie Liu, Yuan Liu, Christian Theobalt, Taku Komura, and Wenping Wang.2021a. NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction. In NeurIPS.

Qiangeng Xu,Zexiang Xu, Julien Philip, Sai Bi, Zhixin Shu, Kalyan Sunkavalli,and Ulrich Neumann. 2022. Point-Nerf: Point-Based Neural Radiance Fields.In CVPR.

Yota Yamamoto, Tomoyoshi Shimobaba, and Tomoyoshi Ito. 2022. HORN-9: Special-purpose computer for electroholography with the Hilbert transform. Opt. Express 30,21 (Oct 2022),38115-38127. doi:10.1364/OE.471720

Daeho Yang,Wontaek Seo,Hyeonseung Yu, Sun Il Kim, Bongsu Shin, Chang-Kun Lee,Seokil Moon, Jungkwuen An, Jong-Young Hong, Geeyoung Sung, et al. 2022. Diffraction-engineered holography:Beyond the depth representation limit of holo-graphic displays. Nature Communications 13, 1 (2022),6012.

Fahri Yaras, Hoonjong Kang, and Levent Onural. 2010. State of the art in holographic displays: a survey. Journal of display technology 6,10(2010),443-454.

Lior Yariv, Jiatao Gu, Yoni Kasten, and Yaron Lipman. 2021. Volume Rendering of Neural Implicit Surfaces. In NeurIPS.

Vickie Ye, Ruilong Li, Justin Kerr, Matias Turkulainen, Brent Yi, Zhuoyang Pan, Otto Seiskari, Jianbo Ye, Jeffrey Hu, Matthew Tancik, and Angjoo Kanazawa. 2024. gsplat: An Open-Source Library for Gaussian Splatting. arXiv preprint arXiv:2409.06765(2024).arXiv:2409.06765 [cs.CV] https://arxiv.org/abs/2409.06765

Han-Ju Yeom and Jae-Hyeung Park. 2016. Calculation of reflectance distribution using angular spectrum convolution in mesh-based computer generated hologram. Optics Express 24,17 (2016),19801-19813.

Dongheon Yoo,Youngjin Jo, Seung-Woo Nam, Chun Chen, and Byoungho Lee. 2021. Optimization of computer-generated holograms featuring phase randomness control. Optics Letters 46, 19 (2021),4769-4772.

Alex Yu, Ruilong Li, Matthew Tancik, Hao Li, Ren Ng, and Angjoo Kanazawa. 2021. PlenOctrees for Real-Time Rendering of Neural Radiance Fields. In ICCV.

Hyeonseung Yu, Youngrok Kim, Daeho Yang,Wontaek Seo, Yunhee Kim,Jong-Young Hong, Hoon Song, Geeyoung Sung, Younghun Sung, Sung-Wook Min,and Hong-Seok Lee. 2023. Deep learning-based incoherent holographic camera enabling acquisition of real-world holograms for hnolographic streaming system. Nature Communications 14, 1 (2023), 3534. doi:10.1038/s41467-023-39329-0

Hao Zhang, Liangcai Cao, and Guofan Jin. 2017a. Computer-generated hologram with occlusion effect using layer-based processing. Applied optics 56, 13 (2017), F138-F143.

Jingzhao Zhang, Nicolas Pégard, Jingshan Zhong, Hillel Adesnik, and Laura Waller. 2017b. 3D computer-generated holography by non-convex optimization.Optica 4, 10(2017),1306-1313.

Yaping Zhang, Houxin Fan, Fan Wang, Xianfeng Gu, Xiaofan Qian, and Ting-Chung Poon. 2022. Polygon-based computer-generated holography: a review of fundamen-tals and recent progress. Applied Optics 61, 5 (2022), B363-B374.

Zhengyun Zhang. 2011. Analysis and synthesis of three-dimensional illumination using partial coherence. Stanford University.

Matthias Zwicker, Hanspeter Pfister, Jeroen Van Baar, and Markus Gross. 2001.EWA volume splatting. In Proceedings Visualization, 2001. VIS'01. IEEE, 29-538.

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 57. Publication date: August 2025. -->

<!-- 57:12 · Choi,Chao et al. -->

<!-- Point-based method Polygon-based method Fast GWS (Ours) Exact GWS (Ours) Target rendering Front focal slice of captured hologram Rear focus Middle focus Front focus Target rendering Front focal slice of captured hologram Rear focus Middle focus Front focus -->
![](https://web-api.textin.com/ocr_image/external/b6119a1114807bdd.jpg)

Fig.6. **Experimentally captured focal stacks of holograms generated using different primitive-based CGH algorithms.** For each CGH baseline, we show the target rendering of its input 3D representation using a pinhole camera model (top row). Sparse point-cloud representations used in point-based methods [Chen and Wilkinson 2009b] inevitably lead to holes in the rendered target image. Polygon-based methods [Matsushima and Nakahara 2009] produce overly smooth results unless an excessive number of polygons are used. Our Gaussian Wave Splatting methods achieve the best results with sharp in-focus regions and more accurate blur in defocus regions. Please refer to the supplementary materials for extensive baseline comparisons.

ACM Trans. Graph., Vol. 44, No. 4, Article 57. Publication date: August 2025.

<!-- Gaussian Wave Splatting for Computer-GeneratedHolography ·57:13 -->

<!-- Rear focal slice Middle focal slice Front focal slice Rear focus Middle focus Front focus -->
![](https://web-api.textin.com/ocr_image/external/121fa60086b0e10a.jpg)

Fig.7. **Experimentally captured focal stacks of exact GWS holograms from different novel viewpoints.** We generate holograms from multiple novel viewpoints using our exact GWS method applied to a single scene representation and capture the corresponding 3D focal stacks at each viewpoint. The results show that GWS achieves accurate 3D refocusing effects across all viewpoints, demonstrating the robustness of our method. See the supplementary video for an additional visualization.

<!-- ACM Trans. Graph., Vol. 44, No. 4, Article 57. Publication date: August 2025. -->

