# Exact cross-check of SignatureTensors.jl against Dante/Virgil. Run from a clone of
# github.com/leonardSchmitz/signature-tensors-in-OSCAR with:  julia --project=. check_signaturetensors.jl
using Oscar, SignatureTensors
const ST = SignatureTensors
q(a, b) = QQ(a) // QQ(b)
nbad = Dict{String,Int}(); ntot = Dict{String,Int}()
function check(label, got, want)
  ntot[label] = get(ntot, label, 0) + 1
  if got != want; nbad[label] = get(nbad, label, 0) + 1; end
end
# case 0: 2x3 grid, 1 channel(s), level 3
let A = [0 3 1 3 3 0]
  Tid = TruncatedTensorAlgebra(QQ, 1, 3; sequence_type=:p2id)
  Tp2 = TruncatedTensorAlgebra(QQ, 1, 3; sequence_type=:p2)
  sid_c = tensor_sequence(sig(Tid, :pwbln; coef=A, shape=[2,3], algorithm=:congruence))[3+1]
  sid_l = tensor_sequence(sig(Tid, :pwbln; coef=A, shape=[2,3], algorithm=:LS26))[3+1]
  sp2_c = tensor_sequence(sig(Tp2, :pwbln; coef=A, shape=[2,3], algorithm=:congruence))[3+1]
  sp2_l = tensor_sequence(sig(Tp2, :pwbln; coef=A, shape=[2,3], algorithm=:LS26))[3+1]
  perms = collect(ST.permutations_1_to_j(3))
  pidx = findfirst(==((1, 2, 3)), perms); check("p2 congruence", sp2_c[1, 1, 1, pidx], q(221, 18)); check("p2 LS26", sp2_l[1, 1, 1, pidx], q(221, 18))
  check("p2id congruence", sid_c[1, 1, 1], q(221, 18)); check("p2id LS26", sid_l[1, 1, 1], q(221, 18))
  pidx = findfirst(==((1, 3, 2)), perms); check("p2 congruence", sp2_c[1, 1, 1, pidx], q(523, 36)); check("p2 LS26", sp2_l[1, 1, 1, pidx], q(523, 36))
  pidx = findfirst(==((2, 1, 3)), perms); check("p2 congruence", sp2_c[1, 1, 1, pidx], q(685, 36)); check("p2 LS26", sp2_l[1, 1, 1, pidx], q(685, 36))
  pidx = findfirst(==((2, 3, 1)), perms); check("p2 congruence", sp2_c[1, 1, 1, pidx], q(1333, 36)); check("p2 LS26", sp2_l[1, 1, 1, pidx], q(1333, 36))
  pidx = findfirst(==((3, 1, 2)), perms); check("p2 congruence", sp2_c[1, 1, 1, pidx], q(1225, 36)); check("p2 LS26", sp2_l[1, 1, 1, pidx], q(1225, 36))
  pidx = findfirst(==((3, 2, 1)), perms); check("p2 congruence", sp2_c[1, 1, 1, pidx], q(448, 9)); check("p2 LS26", sp2_l[1, 1, 1, pidx], q(448, 9))
end
# case 1: 3x3 grid, 2 channel(s), level 2
let A = [0 1 3 1 -2 -2 3 1 0; 2 1 3 -2 -3 0 -1 -2 -3]
  Tid = TruncatedTensorAlgebra(QQ, 2, 2; sequence_type=:p2id)
  Tp2 = TruncatedTensorAlgebra(QQ, 2, 2; sequence_type=:p2)
  sid_c = tensor_sequence(sig(Tid, :pwbln; coef=A, shape=[3,3], algorithm=:congruence))[2+1]
  sid_l = tensor_sequence(sig(Tid, :pwbln; coef=A, shape=[3,3], algorithm=:LS26))[2+1]
  sp2_c = tensor_sequence(sig(Tp2, :pwbln; coef=A, shape=[3,3], algorithm=:congruence))[2+1]
  sp2_l = tensor_sequence(sig(Tp2, :pwbln; coef=A, shape=[3,3], algorithm=:LS26))[2+1]
  perms = collect(ST.permutations_1_to_j(2))
  pidx = findfirst(==((1, 2)), perms); check("p2 congruence", sp2_c[1, 1, pidx], q(25, 4)); check("p2 LS26", sp2_l[1, 1, pidx], q(25, 4))
  check("p2id congruence", sid_c[1, 1], q(25, 4)); check("p2id LS26", sid_l[1, 1], q(25, 4))
  pidx = findfirst(==((2, 1)), perms); check("p2 congruence", sp2_c[1, 1, pidx], q(25, 4)); check("p2 LS26", sp2_l[1, 1, pidx], q(25, 4))
  pidx = findfirst(==((1, 2)), perms); check("p2 congruence", sp2_c[1, 2, pidx], q(-45, 4)); check("p2 LS26", sp2_l[1, 2, pidx], q(-45, 4))
  check("p2id congruence", sid_c[1, 2], q(-45, 4)); check("p2id LS26", sid_l[1, 2], q(-45, 4))
  pidx = findfirst(==((2, 1)), perms); check("p2 congruence", sp2_c[1, 2, pidx], q(-29, 4)); check("p2 LS26", sp2_l[1, 2, pidx], q(-29, 4))
  pidx = findfirst(==((1, 2)), perms); check("p2 congruence", sp2_c[2, 1, pidx], q(1, 4)); check("p2 LS26", sp2_l[2, 1, pidx], q(1, 4))
  check("p2id congruence", sid_c[2, 1], q(1, 4)); check("p2id LS26", sid_l[2, 1], q(1, 4))
  pidx = findfirst(==((2, 1)), perms); check("p2 congruence", sp2_c[2, 1, pidx], q(-27, 4)); check("p2 LS26", sp2_l[2, 1, pidx], q(-27, 4))
  pidx = findfirst(==((1, 2)), perms); check("p2 congruence", sp2_c[2, 2, pidx], q(73, 4)); check("p2 LS26", sp2_l[2, 2, pidx], q(73, 4))
  check("p2id congruence", sid_c[2, 2], q(73, 4)); check("p2id LS26", sid_l[2, 2], q(73, 4))
  pidx = findfirst(==((2, 1)), perms); check("p2 congruence", sp2_c[2, 2, pidx], q(-23, 4)); check("p2 LS26", sp2_l[2, 2, pidx], q(-23, 4))
end
# case 2: 3x2 grid, 2 channel(s), level 3
let A = [1 3 2 2 -3 1; 0 0 2 2 1 2]
  Tid = TruncatedTensorAlgebra(QQ, 2, 3; sequence_type=:p2id)
  Tp2 = TruncatedTensorAlgebra(QQ, 2, 3; sequence_type=:p2)
  sid_c = tensor_sequence(sig(Tid, :pwbln; coef=A, shape=[3,2], algorithm=:congruence))[3+1]
  sid_l = tensor_sequence(sig(Tid, :pwbln; coef=A, shape=[3,2], algorithm=:LS26))[3+1]
  sp2_c = tensor_sequence(sig(Tp2, :pwbln; coef=A, shape=[3,2], algorithm=:congruence))[3+1]
  sp2_l = tensor_sequence(sig(Tp2, :pwbln; coef=A, shape=[3,2], algorithm=:LS26))[3+1]
  perms = collect(ST.permutations_1_to_j(3))
  pidx = findfirst(==((1, 2, 3)), perms); check("p2 congruence", sp2_c[1, 1, 1, pidx], q(49, 3)); check("p2 LS26", sp2_l[1, 1, 1, pidx], q(49, 3))
  check("p2id congruence", sid_c[1, 1, 1], q(49, 3)); check("p2id LS26", sid_l[1, 1, 1], q(49, 3))
  pidx = findfirst(==((1, 3, 2)), perms); check("p2 congruence", sp2_c[1, 1, 1, pidx], q(41, 6)); check("p2 LS26", sp2_l[1, 1, 1, pidx], q(41, 6))
  pidx = findfirst(==((2, 1, 3)), perms); check("p2 congruence", sp2_c[1, 1, 1, pidx], q(95, 6)); check("p2 LS26", sp2_l[1, 1, 1, pidx], q(95, 6))
  pidx = findfirst(==((2, 3, 1)), perms); check("p2 congruence", sp2_c[1, 1, 1, pidx], q(95, 6)); check("p2 LS26", sp2_l[1, 1, 1, pidx], q(95, 6))
  pidx = findfirst(==((3, 1, 2)), perms); check("p2 congruence", sp2_c[1, 1, 1, pidx], q(-85, 6)); check("p2 LS26", sp2_l[1, 1, 1, pidx], q(-85, 6))
  pidx = findfirst(==((3, 2, 1)), perms); check("p2 congruence", sp2_c[1, 1, 1, pidx], q(-14, 3)); check("p2 LS26", sp2_l[1, 1, 1, pidx], q(-14, 3))
  pidx = findfirst(==((1, 2, 3)), perms); check("p2 congruence", sp2_c[1, 1, 2, pidx], q(265, 12)); check("p2 LS26", sp2_l[1, 1, 2, pidx], q(265, 12))
  check("p2id congruence", sid_c[1, 1, 2], q(265, 12)); check("p2id LS26", sid_l[1, 1, 2], q(265, 12))
  pidx = findfirst(==((1, 3, 2)), perms); check("p2 congruence", sp2_c[1, 1, 2, pidx], q(149, 6)); check("p2 LS26", sp2_l[1, 1, 2, pidx], q(149, 6))
  pidx = findfirst(==((2, 1, 3)), perms); check("p2 congruence", sp2_c[1, 1, 2, pidx], q(229, 12)); check("p2 LS26", sp2_l[1, 1, 2, pidx], q(229, 12))
  pidx = findfirst(==((2, 3, 1)), perms); check("p2 congruence", sp2_c[1, 1, 2, pidx], q(64, 3)); check("p2 LS26", sp2_l[1, 1, 2, pidx], q(64, 3))
  pidx = findfirst(==((3, 1, 2)), perms); check("p2 congruence", sp2_c[1, 1, 2, pidx], q(371, 12)); check("p2 LS26", sp2_l[1, 1, 2, pidx], q(371, 12))
  pidx = findfirst(==((3, 2, 1)), perms); check("p2 congruence", sp2_c[1, 1, 2, pidx], q(365, 12)); check("p2 LS26", sp2_l[1, 1, 2, pidx], q(365, 12))
  pidx = findfirst(==((1, 2, 3)), perms); check("p2 congruence", sp2_c[1, 2, 1, pidx], q(31, 3)); check("p2 LS26", sp2_l[1, 2, 1, pidx], q(31, 3))
  check("p2id congruence", sid_c[1, 2, 1], q(31, 3)); check("p2id LS26", sid_l[1, 2, 1], q(31, 3))
  pidx = findfirst(==((1, 3, 2)), perms); check("p2 congruence", sp2_c[1, 2, 1, pidx], q(-7, 6)); check("p2 LS26", sp2_l[1, 2, 1, pidx], q(-7, 6))
  pidx = findfirst(==((2, 1, 3)), perms); check("p2 congruence", sp2_c[1, 2, 1, pidx], q(44, 3)); check("p2 LS26", sp2_l[1, 2, 1, pidx], q(44, 3))
  pidx = findfirst(==((2, 3, 1)), perms); check("p2 congruence", sp2_c[1, 2, 1, pidx], q(-11, 6)); check("p2 LS26", sp2_l[1, 2, 1, pidx], q(-11, 6))
  pidx = findfirst(==((3, 1, 2)), perms); check("p2 congruence", sp2_c[1, 2, 1, pidx], q(-133, 6)); check("p2 LS26", sp2_l[1, 2, 1, pidx], q(-133, 6))
  pidx = findfirst(==((3, 2, 1)), perms); check("p2 congruence", sp2_c[1, 2, 1, pidx], q(-163, 6)); check("p2 LS26", sp2_l[1, 2, 1, pidx], q(-163, 6))
  pidx = findfirst(==((1, 2, 3)), perms); check("p2 congruence", sp2_c[1, 2, 2, pidx], q(385, 18)); check("p2 LS26", sp2_l[1, 2, 2, pidx], q(385, 18))
  check("p2id congruence", sid_c[1, 2, 2], q(385, 18)); check("p2id LS26", sid_l[1, 2, 2], q(385, 18))
  pidx = findfirst(==((1, 3, 2)), perms); check("p2 congruence", sp2_c[1, 2, 2, pidx], q(349, 18)); check("p2 LS26", sp2_l[1, 2, 2, pidx], q(349, 18))
  pidx = findfirst(==((2, 1, 3)), perms); check("p2 congruence", sp2_c[1, 2, 2, pidx], q(505, 18)); check("p2 LS26", sp2_l[1, 2, 2, pidx], q(505, 18))
  pidx = findfirst(==((2, 3, 1)), perms); check("p2 congruence", sp2_c[1, 2, 2, pidx], q(547, 18)); check("p2 LS26", sp2_l[1, 2, 2, pidx], q(547, 18))
  pidx = findfirst(==((3, 1, 2)), perms); check("p2 congruence", sp2_c[1, 2, 2, pidx], q(397, 18)); check("p2 LS26", sp2_l[1, 2, 2, pidx], q(397, 18))
  pidx = findfirst(==((3, 2, 1)), perms); check("p2 congruence", sp2_c[1, 2, 2, pidx], q(475, 18)); check("p2 LS26", sp2_l[1, 2, 2, pidx], q(475, 18))
  pidx = findfirst(==((1, 2, 3)), perms); check("p2 congruence", sp2_c[2, 1, 1, pidx], q(47, 12)); check("p2 LS26", sp2_l[2, 1, 1, pidx], q(47, 12))
  check("p2id congruence", sid_c[2, 1, 1], q(47, 12)); check("p2id LS26", sid_l[2, 1, 1], q(47, 12))
  pidx = findfirst(==((1, 3, 2)), perms); check("p2 congruence", sp2_c[2, 1, 1, pidx], q(-1, 12)); check("p2 LS26", sp2_l[2, 1, 1, pidx], q(-1, 12))
  pidx = findfirst(==((2, 1, 3)), perms); check("p2 congruence", sp2_c[2, 1, 1, pidx], q(4, 3)); check("p2 LS26", sp2_l[2, 1, 1, pidx], q(4, 3))
  pidx = findfirst(==((2, 3, 1)), perms); check("p2 congruence", sp2_c[2, 1, 1, pidx], q(61, 12)); check("p2 LS26", sp2_l[2, 1, 1, pidx], q(61, 12))
  pidx = findfirst(==((3, 1, 2)), perms); check("p2 congruence", sp2_c[2, 1, 1, pidx], q(-20, 3)); check("p2 LS26", sp2_l[2, 1, 1, pidx], q(-20, 3))
  pidx = findfirst(==((3, 2, 1)), perms); check("p2 congruence", sp2_c[2, 1, 1, pidx], q(13, 12)); check("p2 LS26", sp2_l[2, 1, 1, pidx], q(13, 12))
  pidx = findfirst(==((1, 2, 3)), perms); check("p2 congruence", sp2_c[2, 1, 2, pidx], q(155, 36)); check("p2 LS26", sp2_l[2, 1, 2, pidx], q(155, 36))
  check("p2id congruence", sid_c[2, 1, 2], q(155, 36)); check("p2id LS26", sid_l[2, 1, 2], q(155, 36))
  pidx = findfirst(==((1, 3, 2)), perms); check("p2 congruence", sp2_c[2, 1, 2, pidx], q(133, 18)); check("p2 LS26", sp2_l[2, 1, 2, pidx], q(133, 18))
  pidx = findfirst(==((2, 1, 3)), perms); check("p2 congruence", sp2_c[2, 1, 2, pidx], q(-31, 36)); check("p2 LS26", sp2_l[2, 1, 2, pidx], q(-31, 36))
  pidx = findfirst(==((2, 3, 1)), perms); check("p2 congruence", sp2_c[2, 1, 2, pidx], q(-13, 36)); check("p2 LS26", sp2_l[2, 1, 2, pidx], q(-13, 36))
  pidx = findfirst(==((3, 1, 2)), perms); check("p2 congruence", sp2_c[2, 1, 2, pidx], q(53, 9)); check("p2 LS26", sp2_l[2, 1, 2, pidx], q(53, 9))
  pidx = findfirst(==((3, 2, 1)), perms); check("p2 congruence", sp2_c[2, 1, 2, pidx], q(119, 36)); check("p2 LS26", sp2_l[2, 1, 2, pidx], q(119, 36))
  pidx = findfirst(==((1, 2, 3)), perms); check("p2 congruence", sp2_c[2, 2, 1, pidx], q(85, 18)); check("p2 LS26", sp2_l[2, 2, 1, pidx], q(85, 18))
  check("p2id congruence", sid_c[2, 2, 1], q(85, 18)); check("p2id LS26", sid_l[2, 2, 1], q(85, 18))
  pidx = findfirst(==((1, 3, 2)), perms); check("p2 congruence", sp2_c[2, 2, 1, pidx], q(-121, 36)); check("p2 LS26", sp2_l[2, 2, 1, pidx], q(-121, 36))
  pidx = findfirst(==((2, 1, 3)), perms); check("p2 congruence", sp2_c[2, 2, 1, pidx], q(38, 9)); check("p2 LS26", sp2_l[2, 2, 1, pidx], q(38, 9))
  pidx = findfirst(==((2, 3, 1)), perms); check("p2 congruence", sp2_c[2, 2, 1, pidx], q(-85, 36)); check("p2 LS26", sp2_l[2, 2, 1, pidx], q(-85, 36))
  pidx = findfirst(==((3, 1, 2)), perms); check("p2 congruence", sp2_c[2, 2, 1, pidx], q(-451, 36)); check("p2 LS26", sp2_l[2, 2, 1, pidx], q(-451, 36))
  pidx = findfirst(==((3, 2, 1)), perms); check("p2 congruence", sp2_c[2, 2, 1, pidx], q(-397, 36)); check("p2 LS26", sp2_l[2, 2, 1, pidx], q(-397, 36))
  pidx = findfirst(==((1, 2, 3)), perms); check("p2 congruence", sp2_c[2, 2, 2, pidx], q(409, 36)); check("p2 LS26", sp2_l[2, 2, 2, pidx], q(409, 36))
  check("p2id congruence", sid_c[2, 2, 2], q(409, 36)); check("p2id LS26", sid_l[2, 2, 2], q(409, 36))
  pidx = findfirst(==((1, 3, 2)), perms); check("p2 congruence", sp2_c[2, 2, 2, pidx], q(373, 36)); check("p2 LS26", sp2_l[2, 2, 2, pidx], q(373, 36))
  pidx = findfirst(==((2, 1, 3)), perms); check("p2 congruence", sp2_c[2, 2, 2, pidx], q(373, 36)); check("p2 LS26", sp2_l[2, 2, 2, pidx], q(373, 36))
  pidx = findfirst(==((2, 3, 1)), perms); check("p2 congruence", sp2_c[2, 2, 2, pidx], q(319, 36)); check("p2 LS26", sp2_l[2, 2, 2, pidx], q(319, 36))
  pidx = findfirst(==((3, 1, 2)), perms); check("p2 congruence", sp2_c[2, 2, 2, pidx], q(301, 36)); check("p2 LS26", sp2_l[2, 2, 2, pidx], q(301, 36))
  pidx = findfirst(==((3, 2, 1)), perms); check("p2 congruence", sp2_c[2, 2, 2, pidx], q(283, 36)); check("p2 LS26", sp2_l[2, 2, 2, pidx], q(283, 36))
end
# case 3: 4x3 grid, 1 channel(s), level 4
let A = [-2 1 -3 3 1 -3 -3 -3 -2 -2 1 -3]
  Tid = TruncatedTensorAlgebra(QQ, 1, 4; sequence_type=:p2id)
  Tp2 = TruncatedTensorAlgebra(QQ, 1, 4; sequence_type=:p2)
  sid_c = tensor_sequence(sig(Tid, :pwbln; coef=A, shape=[4,3], algorithm=:congruence))[4+1]
  sid_l = tensor_sequence(sig(Tid, :pwbln; coef=A, shape=[4,3], algorithm=:LS26))[4+1]
  sp2_c = tensor_sequence(sig(Tp2, :pwbln; coef=A, shape=[4,3], algorithm=:congruence))[4+1]
  sp2_l = tensor_sequence(sig(Tp2, :pwbln; coef=A, shape=[4,3], algorithm=:LS26))[4+1]
  perms = collect(ST.permutations_1_to_j(4))
  pidx = findfirst(==((1, 2, 3, 4)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(9733, 576)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(9733, 576))
  check("p2id congruence", sid_c[1, 1, 1, 1], q(9733, 576)); check("p2id LS26", sid_l[1, 1, 1, 1], q(9733, 576))
  pidx = findfirst(==((1, 2, 4, 3)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(4151, 192)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(4151, 192))
  pidx = findfirst(==((1, 3, 2, 4)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(12937, 576)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(12937, 576))
  pidx = findfirst(==((1, 3, 4, 2)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(921, 64)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(921, 64))
  pidx = findfirst(==((1, 4, 2, 3)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(2713, 64)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(2713, 64))
  pidx = findfirst(==((1, 4, 3, 2)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(13603, 192)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(13603, 192))
  pidx = findfirst(==((2, 1, 3, 4)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(44437, 576)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(44437, 576))
  pidx = findfirst(==((2, 1, 4, 3)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(14663, 192)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(14663, 192))
  pidx = findfirst(==((2, 3, 1, 4)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(38881, 576)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(38881, 576))
  pidx = findfirst(==((2, 3, 4, 1)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(3489, 64)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(3489, 64))
  pidx = findfirst(==((2, 4, 1, 3)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(4835, 192)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(4835, 192))
  pidx = findfirst(==((2, 4, 3, 1)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(-149, 192)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(-149, 192))
  pidx = findfirst(==((3, 1, 2, 4)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(32017, 576)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(32017, 576))
  pidx = findfirst(==((3, 1, 4, 2)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(3569, 64)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(3569, 64))
  pidx = findfirst(==((3, 2, 1, 4)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(110377, 576)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(110377, 576))
  pidx = findfirst(==((3, 2, 4, 1)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(12313, 64)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(12313, 64))
  pidx = findfirst(==((3, 4, 1, 2)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(6613, 64)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(6613, 64))
  pidx = findfirst(==((3, 4, 2, 1)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(33151, 192)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(33151, 192))
  pidx = findfirst(==((4, 1, 2, 3)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(35609, 576)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(35609, 576))
  pidx = findfirst(==((4, 1, 3, 2)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(28241, 576)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(28241, 576))
  pidx = findfirst(==((4, 2, 1, 3)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(73361, 576)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(73361, 576))
  pidx = findfirst(==((4, 2, 3, 1)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(63161, 576)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(63161, 576))
  pidx = findfirst(==((4, 3, 1, 2)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(110237, 576)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(110237, 576))
  pidx = findfirst(==((4, 3, 2, 1)), perms); check("p2 congruence", sp2_c[1, 1, 1, 1, pidx], q(178685, 576)); check("p2 LS26", sp2_l[1, 1, 1, 1, pidx], q(178685, 576))
end
for lab in sort(collect(keys(ntot))); println(rpad(lab, 18), ": ", get(nbad, lab, 0), " mismatches out of ", ntot[lab]); end

# Timing: LS26 :p2id, scalar random integer membrane on N x N boxes, all levels <= k (exact over QQ)
for (N, k) in [(8, 3), (16, 3), (32, 3), (16, 4), (32, 4), (64, 3)]
  A = rand(-3:3, 1, N*N); T = TruncatedTensorAlgebra(QQ, 1, k; sequence_type=:p2id)
  sig(T, :pwbln; coef=rand(-3:3, 1, 4), shape=[2,2], algorithm=:LS26)   # warm-up / compile
  t = @elapsed sig(T, :pwbln; coef=A, shape=[N,N], algorithm=:LS26)
  println("LS26 p2id  N=$N  k<=$k : $(round(t, digits=3)) s")
end
