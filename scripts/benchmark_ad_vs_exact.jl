using Gridap, Gridap.Adaptivity, Gridap.Geometry
using GridapEmbedded, GridapEmbedded.LevelSetCutters
using GridapTopOpt
using BenchmarkTools

### Serial run-time benchmarks in Section 4.5

function generate_model(D,n)
  domain = (D==2) ? (0,1,0,1) : (0,1,0,1,0,1)
  cell_partition = (D==2) ? (n,n) : (n,n,n)
  base_model = CartesianDiscreteModel(domain,cell_partition)
  ref_model = refine(UnstructuredDiscreteModel(base_model), refinement_method = "barycentric")
  return get_model(ref_model)
end

function run(D,n)
  # Background mesh
  model = generate_model(D,n)
  # Level-set functions and geometries Dφᵢ
  order = 1
  reffe = ReferenceFE(lagrangian,Float64,order)
  Vφᵢ = MultiFieldFESpace([TestFESpace(model,reffe) for i in 1:3])
  if D == 2
    φ1 = x -> cos(2π*x[1])*cos(2π*x[2]) - 0.1sqrt(2)
    φ2 = x -> cos(4π*(x[1]-1/4))*cos(4π*x[2]) - 0.1sqrt(2)
    φ3 = x -> cos(6π*(x[1]-1/6))*cos(6π*x[2]) - 0.1sqrt(2)
  elseif D == 3
    φ1 = x -> cos(2π*x[1])*cos(2π*x[2])*cos(2π*x[3]) - 0.1sqrt(2)
    φ2 = x -> cos(4π*(x[1]-1/4))*cos(4π*x[2])*cos(4π*x[3]) - 0.1sqrt(2)
    φ3 = x -> cos(6π*(x[1]-1/6))*cos(6π*x[2])*cos(6π*x[3]) - 0.1sqrt(2)
  end
  φhᵢ = interpolate([φ1,φ2,φ3],Vφᵢ)
  Dφ₁ = DiscreteGeometryFromFEFunction(φhᵢ[1],model,name="Dφ₁")
  Dφ₂ = DiscreteGeometryFromFEFunction(φhᵢ[2],model,name="Dφ₂")
  Dφ₃ = DiscreteGeometryFromFEFunction(φhᵢ[3],model,name="Dφ₃")
  # Define Ω and dΩ
  Ω1 = intersect(Dφ₁ ∩ !Dφ₂,!Dφ₃,name="Ω1")
  Ω2 = intersect(Dφ₁ ∩ Dφ₂,!Dφ₃,name="Ω2")
  Ω3 = intersect(Dφ₁ ∩ !Dφ₂,Dφ₃,name="Ω3")
  Ω4 = intersect(Dφ₁ ∩ Dφ₂,Dφ₃,name="Ω4")
  Ω5 = intersect(!Dφ₁ ∩ !Dφ₂,!Dφ₃,name="Ω5")
  Ω6 = intersect(!Dφ₁ ∩ Dφ₂,!Dφ₃,name="Ω6")
  Ω7 = intersect(!Dφ₁ ∩ !Dφ₂,Dφ₃,name="Ω7")
  Ω8 = intersect(!Dφ₁ ∩ Dφ₂,Dφ₃,name="Ω8")
  geos = Ω1 ∪ Ω2 ∪ Ω3 ∪ Ω4 ∪ Ω5 ∪ Ω6 ∪ Ω7 ∪ Ω8
  cutgeo = cut(PolytopalLevelSetCutter(),model,geos)
  Ω = DifferentiableTriangulation(cutgeo,"Ω4")
  dΩ = Measure(Ω,2*order)
  # Functional and gradient
  f(x) = sin(x[1])*sin(x[2])
  J(φhᵢ) = ∫(f)dΩ

  function ad_run()
    dJ = gradient(J,φhᵢ);
    assemble_vector(dJ,Vφᵢ)
  end
  ad_run()
  ad = @benchmark $ad_run()

  n1 = ∇(φhᵢ[1])/(norm ∘ (∇(φhᵢ[1])))
  n2 = ∇(φhᵢ[2])/(norm ∘ (∇(φhᵢ[2])))
  n3 = ∇(φhᵢ[3])/(norm ∘ (∇(φhᵢ[3])))
  Γ1 = EmbeddedBoundary(cutgeo,"Ω4","Ω8")
  Γ2 = EmbeddedBoundary(cutgeo,"Ω3","Ω4")
  Γ3 = EmbeddedBoundary(cutgeo,"Ω4","Ω2")
  dΓ1 = Measure(Γ1,order*2)
  dΓ2 = Measure(Γ2,order*2)
  dΓ3 = Measure(Γ3,order*2)
  dJ_analytic((w1,w2,w3)) = -1*∫(f*w1/abs(n1⋅∇(φhᵢ[1])))dΓ1 + -1*∫(f*w2/abs(n2⋅∇(φhᵢ[2])))dΓ2 + -1*∫(f*w3/abs(n3⋅∇(φhᵢ[3])))dΓ3

  function exact_run()
    assemble_vector(dJ_analytic,Vφᵢ);
  end
  exact_run()
  exact = @benchmark $exact_run()
  return ad, exact
end

ad_2d, exact_2d = run(2,64);
ad_3d, exact_3d = run(3,64);


# julia> ad_2d
# BenchmarkTools.Trial: 57 samples with 1 evaluation per sample.
#  Range (min … max):  74.647 ms … 141.029 ms  ┊ GC (min … max):  0.00% … 44.51%
#  Time  (median):     84.695 ms               ┊ GC (median):    10.24%
#  Time  (mean ± σ):   88.304 ms ±  13.922 ms  ┊ GC (mean ± σ):  13.83% ±  9.72%

#           █▇    ▂                                               
#   ▅▃▃▃▃▁▅████▅▁▅█▆▃▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▃▃▁▁▃ ▁
#   74.6 ms         Histogram: frequency by time          138 ms <

#  Memory estimate: 80.40 MiB, allocs estimate: 228928.

# julia> exact_2d
# BenchmarkTools.Trial: 361 samples with 1 evaluation per sample.
#  Range (min … max):  11.284 ms … 22.332 ms  ┊ GC (min … max):  0.00% … 48.19%
#  Time  (median):     11.565 ms              ┊ GC (median):     0.00%
#  Time  (mean ± σ):   13.850 ms ±  3.982 ms  ┊ GC (mean ± σ):  16.45% ± 19.00%

#   ▁█                                                           
#   ██▇▃▁▁▂▁▁▁▂▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▂▃▃▃▃▃▃▃▂ ▂
#   11.3 ms         Histogram: frequency by time        21.5 ms <

#  Memory estimate: 18.24 MiB, allocs estimate: 87258.

# julia> ad_3d
# BenchmarkTools.Trial: 1 sample with 1 evaluation per sample.
#  Single result which took 72.869 s (2.35% GC) to evaluate,
#  with a memory estimate of 125.58 GiB, over 70384117 allocations.

# julia> exact_3d
# BenchmarkTools.Trial: 2 samples with 1 evaluation per sample.
#  Range (min … max):  3.349 s …  3.355 s  ┊ GC (min … max): 1.78% … 1.95%
#  Time  (median):     3.352 s             ┊ GC (median):    1.87%
#  Time  (mean ± σ):   3.352 s ± 4.464 ms  ┊ GC (mean ± σ):  1.87% ± 0.13%

#   █                                                      █  
#   █▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁█ ▁
#   3.35 s        Histogram: frequency by time        3.36 s <

#  Memory estimate: 3.76 GiB, allocs estimate: 87834.