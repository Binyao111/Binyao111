<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero_dark.png">
  <img src="assets/hero_light.png" alt="Binyao Guo. Computational science: scientific machine learning, neural operators, differentiable simulation. A Cahn–Hilliard phase field drawn on 32², 64², 128² and 256² grids." width="100%">
</picture>

I am a computational scientist and PhD researcher at the University of Minnesota, advised by [Prof. QiZhi He](https://qzhe.umn.edu/) in the [Intelligent Mechanics Lab](https://github.com/IntelligentMechanicsLab). I build neural operators, reduced-order models, and differentiable solvers for physical simulation, and I couple the learned models with numerical methods so they can be tested against classical PDE solvers. Applications range from fluid flow and phase separation to wave propagation, electromagnetics, and path-dependent solid mechanics. Most of my work is in Python, JAX, and PyTorch. I am also interested in physics-informed machine learning, topology optimization, data-driven constitutive modeling, and 3D computer vision.

I am also pursuing an M.S. in Computer Science at Minnesota. Before that I earned an M.S. at the University of Illinois Urbana-Champaign (2023) and a dual-degree B.Eng. from the University of Leeds and Southwest Jiaotong University (2021). I hold a UMN Data Science Initiative ADC Graduate Fellowship (2025).

Write to me at [guo00544@umn.edu](mailto:guo00544@umn.edu).

## Selected research

### SANO: resolution-free nonlinear model reduction

<img src="assets/sano_cahn_hilliard.gif" alt="Animated Cahn–Hilliard phase-field evolution: ground truth next to the SANO latent rollout" width="520">

<img src="assets/sano_cross_resolution.png" alt="One SANO latent code decoded without retraining on 32², 64², 128² and 256² grids" width="100%">

The Spectral Autoencoding Neural Operator is a nonlinear model-reduction method that is not tied to one grid: it compresses PDE fields by reducing their spectral degrees of freedom. Hierarchical Fourier-mode reduction, spectral resampling, and projected nonlinear layers remove the fixed-grid dependence of convolutional autoencoders and reduce aliasing. On Navier–Stokes, advection, Cahn–Hilliard, and Darcy fields, one trained model gives consistent outputs and latent codes on 32² to 256² grids. Extended to variational field generation and latent dynamics, it lowers the Wave-equation trajectory error from 0.4353 to 0.1914 (56%) against RONOM at matched latent dimension.

<sub>Top: Cahn–Hilliard rollout, ground truth and SANO. Bottom: a single latent code decoded on four grids.</sub>

### HANO: learning path-dependent materials from short histories

<img src="assets/hano.png" alt="HANO architecture with Fourier layers and attention-enhanced U-Net Fourier layers, and stress–strain loops predicted from a mid-history start by HANO and by a recurrent baseline" width="640">

Recurrent material models are sensitive to the loading-step size and need a prescribed initial hidden state. The History-Aware Neural Operator avoids both by predicting stress from a short, observable strain–stress history, using an autoregressive U-Net, Fourier neural operator, and attention architecture trained with a decaying teacher-forcing schedule. In kinematic-hardening elastoplasticity it lowers the stress NRMSE from 2.3% to 0.6% against the best recurrent baseline. It was also evaluated on irregular histories, noisy data, and anisotropic damage.

First author, *Computer Methods in Applied Mechanics and Engineering* 447, 118358 (2025). [Paper](https://doi.org/10.1016/j.cma.2025.118358), [arXiv](https://arxiv.org/abs/2506.10352), [code](https://github.com/IntelligentMechanicsLab/HANO_inelasticity).

### Neural topology optimization with constrained optimization

<img src="assets/topology_optimization.png" alt="Neural topology optimization framework with a CNN reparameterization and PyGRANSO, three optimized single-material benchmark designs, and a multimaterial design" width="600">

A neural network represents the material density, and compliance is minimized under volume and binary-design constraints with principled constrained optimization (PyGRANSO). I worked on the constraint handling and extended the framework to multimaterial design.

R. Devera, **B. Guo**, B. Liang, Q. He, and J. Sun. Preprint, 2026; under review at *SIAM Journal on Scientific Computing*.

### JAX-NIM: a differentiable meshfree solver with a learned constitutive model

<img src="assets/jax_nim.jpg" alt="JAX-NIM reference solve of a plate with a hole under cyclic J2 plasticity: meshfree nodes, equivalent plastic strain, reaction–displacement loop; and the coupled HANO + NIM stress field compared with the reference" width="100%">

A local-support, sparse reproducing kernel particle method written in JAX. Element tangents are batched with `vmap`, essential boundary conditions are imposed through sparse KKT constraints, and the solve runs on the GPU in double precision. For a plate with a hole under cyclic J2 plasticity with kinematic hardening, the reference solve converges in all 50 load increments (428 nodes, 5,446 integration points, about 60 s). With HANO as the constitutive model inside the same Newton solve, the coupled stress field at the cycle-2 negative peak stays within 1.58% relative L2 of the reference. Part of an NSF project on differentiable solvers and neural constitutive models.

### Verified groundwater-flow solvers from natural language

<img src="assets/llm_darcy_solver.png" alt="Worked example: a plain-English aquifer problem with two pumping wells and layered conductivity, an excerpt of the target finite-volume solver, the computed head field, and a two-grid check that keeps the correct solver and rejects two buggy variants" width="640">

A template generator writes 2D steady Darcy-flow problems in plain English, with heterogeneous and anisotropic conductivity, wells, and mixed boundary conditions, each paired with a second-order finite-volume solver. Generated code is checked by its convergence order on two grids. This check rejects none of 2,000 correct runs and accepts 0.5% of 1,857 single-bug mutants, while execution and mass-balance checks accept over 94% of the same mutants. Qwen3-8B fine-tuned on 2,000 verified solvers passes 99.7% of in-distribution and 99.8% of held-out-combination test problems, level with GPT-6.2 Sol, running locally in about 1,000 generated tokens; the untuned model passes 0%. On pairs of problems that differ in one physical fact, such as a well that injects instead of extracts, it solves both members of only 45% of pairs. Replacing a quarter of the training problems with paraphrases and minimal pairs raises this to 87% with no loss in test accuracy.

**B. Guo** and H. Du. Submitted. [Code](https://github.com/Binyao111/right-numerics-wrong-physics).

## Other PhD projects

<img src="assets/other_phd_work.jpg" alt="Thumbnails: ANSYS HFSS electric field in two waveguides, and two pore-network dissolution patterns" width="560">

- **Electromagnetic field surrogates.** A convolutional autoencoder with a frequency-to-latent regressor, trained on analytical waveguide solutions and ANSYS HFSS fields. With six latent variables the interpolation error is 1.86% for empty and 4.33% for dielectric-loaded waveguides. Manuscript in preparation.
- **DOE Genesis Mission: AI-guided critical mineral extraction.** PCA and autoencoder representations of pore-network dissolution and precipitation fields, with clustering and supervised models relating latent regimes, clogging labels, and reaction–transport parameters.
- **NSRI: generative learning for hypersonic flowfields.** A latent diffusion model trained to generate 2D hypersonic cylinder flowfields, as a learned prior for Bayesian inference from sparse observations.
- **HANO inside JAX-FEM (NSF).** Nonlinear equilibrium solves with Newton iterations, Jacobian-vector products, GMRES, and line search. In a single cyclic J2-plasticity test over 18 load increments, the final-state errors were 2.90% in stress, 1.05% in displacement, and 0.96% in reaction force.
- **Differentiable neural-integrated meshfree method.** Architecture variants, including CNN replacements for dense networks, for forward and inverse finite-strain hyperelasticity (second author, *Engineering with Computers*, 2025).

## Earlier work: 3D vision and robotics

At the University of Illinois Urbana-Champaign (2021–2023).

<table>
  <tr>
    <td width="50%" valign="top">
      <b>Point-cloud quality assessment for large-scale additive manufacturing</b><br>
      <img src="assets/uiuc_pointcloud_qa.png" alt="Workflow from the design model and printed part, through photogrammetry and LiDAR capture, to point-cloud deviation maps, detected surface defects, and segmented layers" width="100%"><br>
      <sub>Photogrammetry and LiDAR point clouds of a printed part are compared with its design geometry through distance, surface-normal, and curvature errors. Defects segmented in 2D images are back-projected onto the 3D reconstruction. M.S. thesis.</sub>
    </td>
    <td width="50%" valign="top">
      <b>UAV defect detection and path planning in AirSim</b><br>
      <img src="assets/uiuc_uav_planning.jpg" alt="AirSim scene with synthetic surface cracks, an image from the virtual UAV camera, and its U-Net segmentation" width="100%"><br>
      <sub>A virtual UAV flies candidate paths through an AirSim scene with synthetic surface cracks. YOLO and U-Net detect and segment the defects, structure-from-motion maps them to 3D, and path planning trades coverage against flight distance.</sub>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td width="180" valign="top"><img src="assets/uiuc_photogrammetry_pointcloud.jpg" alt="Dense colored point cloud of a cracked specimen, reconstructed from photographs with structure-from-motion" width="180"></td>
    <td valign="top">
      <b>Photogrammetric digital twin with 3D defect segmentation</b><br>
      <sub>A U-Net segments surface cracks at pixel level, structure-from-motion reconstructs a dense point cloud from the same photographs, and the crack pixels are back-projected to their 3D locations. A DBSCAN-based filter removes reconstruction noise without user-set parameters. <a href="https://youtu.be/vxCNDFv2IHo">Video</a>.</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>Point-cloud quality assessment: aims and methods</b></summary>
<br>

Large-scale additive manufacturing still lacks systematic, data-driven quality control, and the consistency of layer dimensions during printing had not been studied closely. The thesis addresses three questions:

1. **Global shape.** How closely does the printed part match its intended geometry? The point cloud of the print is compared with the design shape using distance error, normal-angle difference, and curvature error.
2. **Surface defects.** Where are the defects? They are detected in 2D images, and the defect pixels are back-projected into 3D so they can be inspected and measured on the model.
3. **Layer consistency.** Is the print uniform? The uniformity and integrity of the part are evaluated from the consistency of its layer dimensions.

**B. Guo**, M.S. thesis, University of Illinois Urbana-Champaign, 2023.

</details>

<details>
<summary><b>UAV defect detection and path planning: case study</b></summary>
<br>

A framework for planning automated robotic data collection by simulating different flight scenarios and scoring their performance. In the case study, the goal is to choose the best UAV flight path for imaging a large 3D scene:

1. A script adds cracks at random locations to a textured 3D model.
2. The model is imported into AirSim, and a virtual UAV is programmed to fly each candidate path and capture images.
3. YOLO localizes the cracks in each image, and a U-Net segments them at pixel level.
4. Structure-from-motion maps the detected defects onto the 3D model.
5. Quantitative metrics computed on the mapped defects score each path and guide flight planning for real UAV missions.

Related paper: publication 8 below.

</details>

## Publications

**Journal articles**

1. **B. Guo**, Z. Lin, and Q. He. History-Aware Neural Operator: Robust Data-Driven Constitutive Modeling of Path-Dependent Materials. *Computer Methods in Applied Mechanics and Engineering* 447, 118358, 2025. [Paper](https://doi.org/10.1016/j.cma.2025.118358), [arXiv](https://arxiv.org/abs/2506.10352), [code](https://github.com/IntelligentMechanicsLab/HANO_inelasticity)
2. H. Du, **B. Guo**, and Q. He. Differentiable Neural-Integrated Meshfree Method for Forward and Inverse Modeling of Finite Strain Hyperelasticity. *Engineering with Computers* 41, 1597–1617, 2025. [Paper](https://doi.org/10.1007/s00366-024-02090-z), [arXiv](https://arxiv.org/abs/2407.11183)

**Preprints and manuscripts**

3. H. Du, **B. Guo**, and Y. Pan. JAX-WAVE: A Differentiable Physics-Supervised Framework for Inverse Wave Design in Heterogeneous Media. arXiv:2611.13826, 2026. [arXiv](https://arxiv.org/abs/2611.13826)
4. R. Devera, **B. Guo**, B. Liang, Q. He, and J. Sun. Neural Topology Optimization with Principled Constrained Optimization. Preprint, 2026; under review at *SIAM Journal on Scientific Computing*.
5. **B. Guo** and Q. He. Spectral Autoencoding Neural Operator (SANO): Discretization-Consistent Nonlinear Reduced Representations of Scientific Fields. Manuscript in preparation.
6. S. Dietterich, **B. Guo**, S. Hanany, and Q. He. Advancing Data-Driven Electromagnetics Simulations with the Convolutional Auto-Encoder. Manuscript in preparation.
7. **B. Guo** and H. Du. Verified Numerics from Natural Language: Teaching a Small Language Model to Write Groundwater-Flow Solvers. Submitted. [Code](https://github.com/Binyao111/right-numerics-wrong-physics)

**Conference papers**

8. Y. Zhao, **B. Guo**, I. Aziz, and M. Alipour. An Optimization Framework for UAS-Based Infrastructure Inspection Path Planning. *ASCE i3CE 2023*, 890–898, 2023. [Paper](https://doi.org/10.1061/9780784485248.107)
9. Y. Zhao, **B. Guo**, H. Che, and M. Alipour. Developing Human Sensing Platforms for Digitizing Visual Inspections of Critical Infrastructure. *ASCE Conference Proceedings*, 340–353, 2023. [Paper](https://doi.org/10.1061/9780784484777.030)

**Thesis**

10. **B. Guo**. Quality Assessment of 3D Printed Concrete Through Point Cloud Data Analysis. M.S. thesis, University of Illinois Urbana-Champaign, 2023.

## Tools

**Programming and frameworks.** Python, JAX, PyTorch, MATLAB, automatic differentiation.<br>
**Numerical methods.** FEM, RKPM, Newton methods, JVP and GMRES, Fourier representations, PCA and POD, nonlinear mechanics, ANSYS HFSS, Abaqus.<br>
**Scientific machine learning.** Neural operators, autoencoders and VAEs, latent diffusion, Neural ODE surrogates, autoregressive training, cross-resolution evaluation.<br>
**Language models for scientific code.** LoRA supervised fine-tuning of open-weight LLMs, verifier-filtered training data, convergence-order checks of generated solvers.<img src="https://komarev.com/ghpvc/?username=Binyao111" width="0" height="0" alt="">

<details>
<summary><b>Beyond research</b></summary>
<br>

Outside research I spend my time on travel, fitness, and cooking.

<img src="assets/life_boat.jpg" alt="Out on the water at dusk, with a city skyline behind" width="120"> <img src="assets/life_skydive.jpg" alt="A tandem skydive under canopy" width="120"> <img src="assets/life_flight.jpg" alt="A scenic flight, wearing a headset" width="120"> <img src="assets/life_gym.jpg" alt="Training at the gym" width="120"> <img src="assets/life_dumplings.jpg" alt="A tray of homemade dumplings" width="120"> <img src="assets/life_dinner.jpg" alt="A home-cooked dinner spread" width="120">

<sub>On the water, a tandem skydive, a scenic flight, the gym, and two home-cooked meals.</sub>

</details>
