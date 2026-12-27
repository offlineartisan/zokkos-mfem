// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#ifndef MFEM_BILININTEG_DIFFUSION_KERNELS_HPP
#define MFEM_BILININTEG_DIFFUSION_KERNELS_HPP

#include "../../config/config.hpp"
#include "../../general/array.hpp"
#include "../../general/forall.hpp"
#include "../../linalg/dtensor.hpp"
#include "../../linalg/vector.hpp"
#include "../bilininteg.hpp"

#include "bilininteg_diffusion_pa_simplices.hpp"

#include <cmath>
#include <cstring>
#include <type_traits>

namespace mfem
{

/// \cond DO_NOT_DOCUMENT
namespace internal
{

void PADiffusionSetup(const int dim,
                      const int sdim,
                      const int D1D,
                      const int Q1D,
                      const int coeffDim,
                      const int NE,
                      const Array<real_t> &W,
                      const Vector &J,
                      const Vector &C,
                      Vector &D);

// PA Diffusion Assemble 2D f
template<int T_SDIM>
void PADiffusionSetup2D(const int Q1D,
                        const int coeffDim,
                        const int NE,
                        const Array<real_t> &w,
                        const Vector &j,
                        const Vector &c,
                        Vector &d);

// PA Diffusion Assemble 3D kernel
void PADiffusionSetup3D(const int Q1D,
                        const int coeffDim,
                        const int NE,
                        const Array<real_t> &w,
                        const Vector &j,
                        const Vector &c,
                        Vector &d);

#ifdef MFEM_USE_OCCA
// OCCA 2D Assemble kernel
void OccaPADiffusionSetup2D(const int D1D,
                            const int Q1D,
                            const int NE,
                            const Array<real_t> &W,
                            const Vector &J,
                            const Vector &C,
                            Vector &op);

// OCCA 3D Assemble kernel
void OccaPADiffusionSetup3D(const int D1D,
                            const int Q1D,
                            const int NE,
                            const Array<real_t> &W,
                            const Vector &J,
                            const Vector &C,
                            Vector &op);
#endif // MFEM_USE_OCCA

void PADiffusionAssembleDiagonal(const int dim,
                                 const int D1D,
                                 const int Q1D,
                                 const int NE,
                                 const bool symm,
                                 const Array<real_t> &B,
                                 const Array<real_t> &G,
                                 const Vector &D,
                                 Vector &Y);

// PA Diffusion Diagonal 2D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void PADiffusionDiagonal2D(const int NE,
                                  const bool symmetric,
                                  const Array<real_t> &b,
                                  const Array<real_t> &g,
                                  const Vector &d,
                                  Vector &y,
                                  const int d1d = 0,
                                  const int q1d = 0)
{
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   MFEM_VERIFY(D1D <= DeviceDofQuadLimits::Get().MAX_D1D, "");
   MFEM_VERIFY(Q1D <= DeviceDofQuadLimits::Get().MAX_Q1D, "");
   auto B = Reshape(b.Read(), Q1D, D1D);
   auto G = Reshape(g.Read(), Q1D, D1D);
   // note the different shape for D, if this is a symmetric matrix we only
   // store necessary entries
   auto D = Reshape(d.Read(), Q1D*Q1D, symmetric ? 3 : 4, NE);
   auto Y = Reshape(y.ReadWrite(), D1D, D1D, NE);
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      // gradphi \cdot Q \gradphi has four terms
      real_t QD0[MQ1][MD1];
      real_t QD1[MQ1][MD1];
      real_t QD2[MQ1][MD1];
      for (int qx = 0; qx < Q1D; ++qx)
      {
         for (int dy = 0; dy < D1D; ++dy)
         {
            QD0[qx][dy] = 0.0;
            QD1[qx][dy] = 0.0;
            QD2[qx][dy] = 0.0;
            for (int qy = 0; qy < Q1D; ++qy)
            {
               const int q = qx + qy * Q1D;
               const real_t D00 = D(q,0,e);
               const real_t D10 = D(q,1,e);
               const real_t D01 = symmetric ? D10 : D(q,2,e);
               const real_t D11 = symmetric ? D(q,2,e) : D(q,3,e);
               QD0[qx][dy] += B(qy, dy) * B(qy, dy) * D00;
               QD1[qx][dy] += B(qy, dy) * G(qy, dy) * (D01 + D10);
               QD2[qx][dy] += G(qy, dy) * G(qy, dy) * D11;
            }
         }
      }
      for (int dy = 0; dy < D1D; ++dy)
      {
         for (int dx = 0; dx < D1D; ++dx)
         {
            for (int qx = 0; qx < Q1D; ++qx)
            {
               Y(dx,dy,e) += G(qx, dx) * G(qx, dx) * QD0[qx][dy];
               Y(dx,dy,e) += G(qx, dx) * B(qx, dx) * QD1[qx][dy];
               Y(dx,dy,e) += B(qx, dx) * B(qx, dx) * QD2[qx][dy];
            }
         }
      }
   });
}

namespace diffusion
{
constexpr int ipow(int x, int p) { return p == 0 ? 1 : x*ipow(x, p-1); }
constexpr int D11(int x) { return (11 - x)/2; }
constexpr int D10(int x) { return (10 - x)/2; }
constexpr int NBZApply(int D1D)
{
   return ipow(2, D11(D1D) >= 0 ? D11(D1D) : 0);
}
constexpr int NBZDiagonal(int D1D)
{
   return ipow(2, D10(D1D) >= 0 ? D10(D1D) : 0);
}
}

// Shared memory PA Diffusion Diagonal 2D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void SmemPADiffusionDiagonal2D(const int NE,
                                      const bool symmetric,
                                      const Array<real_t> &b_,
                                      const Array<real_t> &g_,
                                      const Vector &d_,
                                      Vector &y_,
                                      const int d1d = 0,
                                      const int q1d = 0)
{
   static constexpr int T_NBZ = diffusion::NBZDiagonal(T_D1D);
   static constexpr int NBZ = T_NBZ ? T_NBZ : 1;
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   const int max_q1d = T_Q1D ? T_Q1D : DeviceDofQuadLimits::Get().MAX_Q1D;
   const int max_d1d = T_D1D ? T_D1D : DeviceDofQuadLimits::Get().MAX_D1D;
   MFEM_VERIFY(D1D <= max_d1d, "");
   MFEM_VERIFY(Q1D <= max_q1d, "");
   auto b = Reshape(b_.Read(), Q1D, D1D);
   auto g = Reshape(g_.Read(), Q1D, D1D);
   auto D = Reshape(d_.Read(), Q1D*Q1D, symmetric ? 3 : 4, NE);
   auto Y = Reshape(y_.ReadWrite(), D1D, D1D, NE);
   mfem::forall_2D_batch(NE, Q1D, Q1D, NBZ, [=] MFEM_HOST_DEVICE (int e)
   {
      const int tidz = MFEM_THREAD_ID(z);
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      MFEM_SHARED real_t BG[2][MQ1*MD1];
      real_t (*B)[MD1] = (real_t (*)[MD1]) (BG+0);
      real_t (*G)[MD1] = (real_t (*)[MD1]) (BG+1);
      MFEM_SHARED real_t QD[3][NBZ][MQ1][MD1];
      real_t (*QD0)[MD1] = (real_t (*)[MD1])(QD[0] + tidz);
      real_t (*QD1)[MD1] = (real_t (*)[MD1])(QD[1] + tidz);
      real_t (*QD2)[MD1] = (real_t (*)[MD1])(QD[2] + tidz);
      if (tidz == 0)
      {
         MFEM_FOREACH_THREAD(d,y,D1D)
         {
            MFEM_FOREACH_THREAD(q,x,Q1D)
            {
               B[q][d] = b(q,d);
               G[q][d] = g(q,d);
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         MFEM_FOREACH_THREAD(dy,y,D1D)
         {
            QD0[qx][dy] = 0.0;
            QD1[qx][dy] = 0.0;
            QD2[qx][dy] = 0.0;
            for (int qy = 0; qy < Q1D; ++qy)
            {
               const int q = qx + qy * Q1D;
               const real_t D00 = D(q,0,e);
               const real_t D10 = D(q,1,e);
               const real_t D01 = symmetric ? D10 : D(q,2,e);
               const real_t D11 = symmetric ? D(q,2,e) : D(q,3,e);
               const real_t By = B[qy][dy];
               const real_t Gy = G[qy][dy];
               const real_t BBy = By * By;
               const real_t BGy = By * Gy;
               const real_t GGy = Gy * Gy;
               QD0[qx][dy] += BBy * D00;
               QD1[qx][dy] += BGy * (D01 + D10);
               QD2[qx][dy] += GGy * D11;
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            for (int qx = 0; qx < Q1D; ++qx)
            {
               const real_t Bx = B[qx][dx];
               const real_t Gx = G[qx][dx];
               const real_t BBx = Bx * Bx;
               const real_t BGx = Bx * Gx;
               const real_t GGx = Gx * Gx;
               Y(dx,dy,e) += GGx * QD0[qx][dy];
               Y(dx,dy,e) += BGx * QD1[qx][dy];
               Y(dx,dy,e) += BBx * QD2[qx][dy];
            }
         }
      }
   });
}

// PA Diffusion Diagonal 3D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void PADiffusionDiagonal3D(const int NE,
                                  const bool symmetric,
                                  const Array<real_t> &b,
                                  const Array<real_t> &g,
                                  const Vector &d,
                                  Vector &y,
                                  const int d1d = 0,
                                  const int q1d = 0)
{
   constexpr int DIM = 3;
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   const int max_q1d = T_Q1D ? T_Q1D : DeviceDofQuadLimits::Get().MAX_Q1D;
   const int max_d1d = T_D1D ? T_D1D : DeviceDofQuadLimits::Get().MAX_D1D;
   MFEM_VERIFY(D1D <= max_d1d, "");
   MFEM_VERIFY(Q1D <= max_q1d, "");
   auto B = Reshape(b.Read(), Q1D, D1D);
   auto G = Reshape(g.Read(), Q1D, D1D);
   auto Q = Reshape(d.Read(), Q1D*Q1D*Q1D, symmetric ? 6 : 9, NE);
   auto Y = Reshape(y.ReadWrite(), D1D, D1D, D1D, NE);
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      real_t QQD[MQ1][MQ1][MD1];
      real_t QDD[MQ1][MD1][MD1];
      for (int i = 0; i < DIM; ++i)
      {
         for (int j = 0; j < DIM; ++j)
         {
            // first tensor contraction, along z direction
            for (int qx = 0; qx < Q1D; ++qx)
            {
               for (int qy = 0; qy < Q1D; ++qy)
               {
                  for (int dz = 0; dz < D1D; ++dz)
                  {
                     QQD[qx][qy][dz] = 0.0;
                     for (int qz = 0; qz < Q1D; ++qz)
                     {
                        const int q = qx + (qy + qz * Q1D) * Q1D;
                        const int ksym = j >= i ?
                                         3 - (3-i)*(2-i)/2 + j:
                                         3 - (3-j)*(2-j)/2 + i;
                        const int k = symmetric ? ksym : (i*DIM) + j;
                        const real_t O = Q(q,k,e);
                        const real_t Bz = B(qz,dz);
                        const real_t Gz = G(qz,dz);
                        const real_t L = i==2 ? Gz : Bz;
                        const real_t R = j==2 ? Gz : Bz;
                        QQD[qx][qy][dz] += L * O * R;
                     }
                  }
               }
            }
            // second tensor contraction, along y direction
            for (int qx = 0; qx < Q1D; ++qx)
            {
               for (int dz = 0; dz < D1D; ++dz)
               {
                  for (int dy = 0; dy < D1D; ++dy)
                  {
                     QDD[qx][dy][dz] = 0.0;
                     for (int qy = 0; qy < Q1D; ++qy)
                     {
                        const real_t By = B(qy,dy);
                        const real_t Gy = G(qy,dy);
                        const real_t L = i==1 ? Gy : By;
                        const real_t R = j==1 ? Gy : By;
                        QDD[qx][dy][dz] += L * QQD[qx][qy][dz] * R;
                     }
                  }
               }
            }
            // third tensor contraction, along x direction
            for (int dz = 0; dz < D1D; ++dz)
            {
               for (int dy = 0; dy < D1D; ++dy)
               {
                  for (int dx = 0; dx < D1D; ++dx)
                  {
                     for (int qx = 0; qx < Q1D; ++qx)
                     {
                        const real_t Bx = B(qx,dx);
                        const real_t Gx = G(qx,dx);
                        const real_t L = i==0 ? Gx : Bx;
                        const real_t R = j==0 ? Gx : Bx;
                        Y(dx, dy, dz, e) += L * QDD[qx][dy][dz] * R;
                     }
                  }
               }
            }
         }
      }
   });
}

// Shared memory PA Diffusion Diagonal 3D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void SmemPADiffusionDiagonal3D(const int NE,
                                      const bool symmetric,
                                      const Array<real_t> &b_,
                                      const Array<real_t> &g_,
                                      const Vector &d_,
                                      Vector &y_,
                                      const int d1d = 0,
                                      const int q1d = 0)
{
   constexpr int DIM = 3;
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   const int max_q1d = T_Q1D ? T_Q1D : DeviceDofQuadLimits::Get().MAX_Q1D;
   const int max_d1d = T_D1D ? T_D1D : DeviceDofQuadLimits::Get().MAX_D1D;
   MFEM_VERIFY(D1D <= max_d1d, "");
   MFEM_VERIFY(Q1D <= max_q1d, "");
   auto b = Reshape(b_.Read(), Q1D, D1D);
   auto g = Reshape(g_.Read(), Q1D, D1D);
   auto D = Reshape(d_.Read(), Q1D*Q1D*Q1D, symmetric ? 6 : 9, NE);
   auto Y = Reshape(y_.ReadWrite(), D1D, D1D, D1D, NE);
   mfem::forall_3D(NE, Q1D, Q1D, Q1D, [=] MFEM_HOST_DEVICE (int e)
   {
      const int tidz = MFEM_THREAD_ID(z);
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      MFEM_SHARED real_t BG[2][MQ1*MD1];
      real_t (*B)[MD1] = (real_t (*)[MD1]) (BG+0);
      real_t (*G)[MD1] = (real_t (*)[MD1]) (BG+1);
      MFEM_SHARED real_t QQD[MQ1][MQ1][MD1];
      MFEM_SHARED real_t QDD[MQ1][MD1][MD1];
      if (tidz == 0)
      {
         MFEM_FOREACH_THREAD(d,y,D1D)
         {
            MFEM_FOREACH_THREAD(q,x,Q1D)
            {
               B[q][d] = b(q,d);
               G[q][d] = g(q,d);
            }
         }
      }
      MFEM_SYNC_THREAD;
      for (int i = 0; i < DIM; ++i)
      {
         for (int j = 0; j < DIM; ++j)
         {
            // first tensor contraction, along z direction
            MFEM_FOREACH_THREAD(qx,x,Q1D)
            {
               MFEM_FOREACH_THREAD(qy,y,Q1D)
               {
                  MFEM_FOREACH_THREAD(dz,z,D1D)
                  {
                     QQD[qx][qy][dz] = 0.0;
                     for (int qz = 0; qz < Q1D; ++qz)
                     {
                        const int q = qx + (qy + qz * Q1D) * Q1D;
                        const int ksym = j >= i ?
                                         3 - (3-i)*(2-i)/2 + j:
                                         3 - (3-j)*(2-j)/2 + i;
                        const int k = symmetric ? ksym : (i*DIM) + j;
                        const real_t O = D(q,k,e);
                        const real_t Bz = B[qz][dz];
                        const real_t Gz = G[qz][dz];
                        const real_t L = i==2 ? Gz : Bz;
                        const real_t R = j==2 ? Gz : Bz;
                        QQD[qx][qy][dz] += L * O * R;
                     }
                  }
               }
            }
            MFEM_SYNC_THREAD;
            // second tensor contraction, along y direction
            MFEM_FOREACH_THREAD(qx,x,Q1D)
            {
               MFEM_FOREACH_THREAD(dz,z,D1D)
               {
                  MFEM_FOREACH_THREAD(dy,y,D1D)
                  {
                     QDD[qx][dy][dz] = 0.0;
                     for (int qy = 0; qy < Q1D; ++qy)
                     {
                        const real_t By = B[qy][dy];
                        const real_t Gy = G[qy][dy];
                        const real_t L = i==1 ? Gy : By;
                        const real_t R = j==1 ? Gy : By;
                        QDD[qx][dy][dz] += L * QQD[qx][qy][dz] * R;
                     }
                  }
               }
            }
            MFEM_SYNC_THREAD;
            // third tensor contraction, along x direction
            MFEM_FOREACH_THREAD(dz,z,D1D)
            {
               MFEM_FOREACH_THREAD(dy,y,D1D)
               {
                  MFEM_FOREACH_THREAD(dx,x,D1D)
                  {
                     for (int qx = 0; qx < Q1D; ++qx)
                     {
                        const real_t Bx = B[qx][dx];
                        const real_t Gx = G[qx][dx];
                        const real_t L = i==0 ? Gx : Bx;
                        const real_t R = j==0 ? Gx : Bx;
                        Y(dx, dy, dz, e) += L * QDD[qx][dy][dz] * R;
                     }
                  }
               }
            }
         }
      }
   });
}

#ifdef MFEM_USE_OCCA
// OCCA PA Diffusion Apply 2D kernel
void OccaPADiffusionApply2D(const int D1D,
                            const int Q1D,
                            const int NE,
                            const Array<real_t> &B,
                            const Array<real_t> &G,
                            const Array<real_t> &Bt,
                            const Array<real_t> &Gt,
                            const Vector &D,
                            const Vector &X,
                            Vector &Y);

// OCCA PA Diffusion Apply 3D kernel
void OccaPADiffusionApply3D(const int D1D,
                            const int Q1D,
                            const int NE,
                            const Array<real_t> &B,
                            const Array<real_t> &G,
                            const Array<real_t> &Bt,
                            const Array<real_t> &Gt,
                            const Vector &D,
                            const Vector &X,
                            Vector &Y);
#endif // MFEM_USE_OCCA

// PA Diffusion Apply 2D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void PADiffusionApply2D(const int NE,
                               const bool symmetric,
                               const Array<real_t> &b_,
                               const Array<real_t> &g_,
                               const Array<real_t> &bt_,
                               const Array<real_t> &gt_,
                               const Vector &d_,
                               const Vector &x_,
                               Vector &y_,
                               const int d1d = 0,
                               const int q1d = 0)
{
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   MFEM_VERIFY(D1D <= DeviceDofQuadLimits::Get().MAX_D1D, "");
   MFEM_VERIFY(Q1D <= DeviceDofQuadLimits::Get().MAX_Q1D, "");
   auto B = Reshape(b_.Read(), Q1D, D1D);
   auto G = Reshape(g_.Read(), Q1D, D1D);
   auto Bt = Reshape(bt_.Read(), D1D, Q1D);
   auto Gt = Reshape(gt_.Read(), D1D, Q1D);
   auto D = Reshape(d_.Read(), Q1D*Q1D, symmetric ? 3 : 4, NE);
   auto X = Reshape(x_.Read(), D1D, D1D, NE);
   auto Y = Reshape(y_.ReadWrite(), D1D, D1D, NE);
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      // the following variables are evaluated at compile time
      constexpr int max_D1D = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      constexpr int max_Q1D = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;

      real_t grad[max_Q1D][max_Q1D][2];
      for (int qy = 0; qy < Q1D; ++qy)
      {
         for (int qx = 0; qx < Q1D; ++qx)
         {
            grad[qy][qx][0] = 0.0;
            grad[qy][qx][1] = 0.0;
         }
      }
      for (int dy = 0; dy < D1D; ++dy)
      {
         real_t gradX[max_Q1D][2];
         for (int qx = 0; qx < Q1D; ++qx)
         {
            gradX[qx][0] = 0.0;
            gradX[qx][1] = 0.0;
         }
         for (int dx = 0; dx < D1D; ++dx)
         {
            const real_t s = X(dx,dy,e);
            for (int qx = 0; qx < Q1D; ++qx)
            {
               gradX[qx][0] += s * B(qx,dx);
               gradX[qx][1] += s * G(qx,dx);
            }
         }
         for (int qy = 0; qy < Q1D; ++qy)
         {
            const real_t wy  = B(qy,dy);
            const real_t wDy = G(qy,dy);
            for (int qx = 0; qx < Q1D; ++qx)
            {
               grad[qy][qx][0] += gradX[qx][1] * wy;
               grad[qy][qx][1] += gradX[qx][0] * wDy;
            }
         }
      }
      // Calculate Dxy, xDy in plane
      for (int qy = 0; qy < Q1D; ++qy)
      {
         for (int qx = 0; qx < Q1D; ++qx)
         {
            const int q = qx + qy * Q1D;

            const real_t O11 = D(q,0,e);
            const real_t O21 = D(q,1,e);
            const real_t O12 = symmetric ? O21 : D(q,2,e);
            const real_t O22 = symmetric ? D(q,2,e) : D(q,3,e);

            const real_t gradX = grad[qy][qx][0];
            const real_t gradY = grad[qy][qx][1];

            grad[qy][qx][0] = (O11 * gradX) + (O12 * gradY);
            grad[qy][qx][1] = (O21 * gradX) + (O22 * gradY);
         }
      }
      for (int qy = 0; qy < Q1D; ++qy)
      {
         real_t gradX[max_D1D][2];
         for (int dx = 0; dx < D1D; ++dx)
         {
            gradX[dx][0] = 0;
            gradX[dx][1] = 0;
         }
         for (int qx = 0; qx < Q1D; ++qx)
         {
            const real_t gX = grad[qy][qx][0];
            const real_t gY = grad[qy][qx][1];
            for (int dx = 0; dx < D1D; ++dx)
            {
               const real_t wx  = Bt(dx,qx);
               const real_t wDx = Gt(dx,qx);
               gradX[dx][0] += gX * wDx;
               gradX[dx][1] += gY * wx;
            }
         }
         for (int dy = 0; dy < D1D; ++dy)
         {
            const real_t wy  = Bt(dy,qy);
            const real_t wDy = Gt(dy,qy);
            for (int dx = 0; dx < D1D; ++dx)
            {
               Y(dx,dy,e) += ((gradX[dx][0] * wy) + (gradX[dx][1] * wDy));
            }
         }
      }
   });
}

// Shared memory PA Diffusion Apply 2D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void SmemPADiffusionApply2D(const int NE,
                                   const bool symmetric,
                                   const Array<real_t> &b_,
                                   const Array<real_t> &g_,
                                   const Array<real_t> &,
                                   const Array<real_t> &,
                                   const Vector &d_,
                                   const Vector &x_,
                                   Vector &y_,
                                   const int d1d = 0,
                                   const int q1d = 0)
{
   static constexpr int T_NBZ = diffusion::NBZApply(T_D1D);
   static constexpr int NBZ = T_NBZ ? T_NBZ : 1;
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   const int max_q1d = T_Q1D ? T_Q1D : DeviceDofQuadLimits::Get().MAX_Q1D;
   const int max_d1d = T_D1D ? T_D1D : DeviceDofQuadLimits::Get().MAX_D1D;
   MFEM_VERIFY(D1D <= max_d1d, "");
   MFEM_VERIFY(Q1D <= max_q1d, "");
   auto b = Reshape(b_.Read(), Q1D, D1D);
   auto g = Reshape(g_.Read(), Q1D, D1D);
   auto D = Reshape(d_.Read(), Q1D*Q1D, symmetric ? 3 : 4, NE);
   auto x = Reshape(x_.Read(), D1D, D1D, NE);
   auto Y = Reshape(y_.ReadWrite(), D1D, D1D, NE);
   mfem::forall_2D_batch(NE, Q1D, Q1D, NBZ, [=] MFEM_HOST_DEVICE(int e)
   {
      const int tidz = MFEM_THREAD_ID(z);
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      MFEM_SHARED real_t sBG[2][MQ1*MD1];
      real_t (*B)[MD1] = (real_t (*)[MD1]) (sBG+0);
      real_t (*G)[MD1] = (real_t (*)[MD1]) (sBG+1);
      real_t (*Bt)[MQ1] = (real_t (*)[MQ1]) (sBG+0);
      real_t (*Gt)[MQ1] = (real_t (*)[MQ1]) (sBG+1);
      MFEM_SHARED real_t Xz[NBZ][MD1][MD1];
      MFEM_SHARED real_t GD[2][NBZ][MD1][MQ1];
      MFEM_SHARED real_t GQ[2][NBZ][MQ1][MQ1];
      real_t (*X)[MD1] = (real_t (*)[MD1])(Xz + tidz);
      real_t (*DQ0)[MQ1] = (real_t (*)[MQ1])(GD[0] + tidz);
      real_t (*DQ1)[MQ1] = (real_t (*)[MQ1])(GD[1] + tidz);
      real_t (*QQ0)[MQ1] = (real_t (*)[MQ1])(GQ[0] + tidz);
      real_t (*QQ1)[MQ1] = (real_t (*)[MQ1])(GQ[1] + tidz);
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            X[dy][dx] = x(dx,dy,e);
         }
      }
      if (tidz == 0)
      {
         MFEM_FOREACH_THREAD(dy,y,D1D)
         {
            MFEM_FOREACH_THREAD(q,x,Q1D)
            {
               B[q][dy] = b(q,dy);
               G[q][dy] = g(q,dy);
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            real_t u = 0.0;
            real_t v = 0.0;
            for (int dx = 0; dx < D1D; ++dx)
            {
               const real_t coords = X[dy][dx];
               u += B[qx][dx] * coords;
               v += G[qx][dx] * coords;
            }
            DQ0[dy][qx] = u;
            DQ1[dy][qx] = v;
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            real_t u = 0.0;
            real_t v = 0.0;
            for (int dy = 0; dy < D1D; ++dy)
            {
               u += DQ1[dy][qx] * B[qy][dy];
               v += DQ0[dy][qx] * G[qy][dy];
            }
            QQ0[qy][qx] = u;
            QQ1[qy][qx] = v;
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(qx,x,Q1D)
         {
            const int q = (qx + ((qy) * Q1D));
            const real_t O11 = D(q,0,e);
            const real_t O21 = D(q,1,e);
            const real_t O12 = symmetric ? O21 : D(q,2,e);
            const real_t O22 = symmetric ? D(q,2,e) : D(q,3,e);
            const real_t gX = QQ0[qy][qx];
            const real_t gY = QQ1[qy][qx];
            QQ0[qy][qx] = (O11 * gX) + (O12 * gY);
            QQ1[qy][qx] = (O21 * gX) + (O22 * gY);
         }
      }
      MFEM_SYNC_THREAD;
      if (tidz == 0)
      {
         MFEM_FOREACH_THREAD(dy,y,D1D)
         {
            MFEM_FOREACH_THREAD(q,x,Q1D)
            {
               Bt[dy][q] = b(q,dy);
               Gt[dy][q] = g(q,dy);
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qy,y,Q1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            real_t u = 0.0;
            real_t v = 0.0;
            for (int qx = 0; qx < Q1D; ++qx)
            {
               u += Gt[dx][qx] * QQ0[qy][qx];
               v += Bt[dx][qx] * QQ1[qy][qx];
            }
            DQ0[dx][qy] = u;
            DQ1[dx][qy] = v;
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(dy,y,D1D)
      {
         MFEM_FOREACH_THREAD(dx,x,D1D)
         {
            real_t u = 0.0;
            real_t v = 0.0;
            for (int qy = 0; qy < Q1D; ++qy)
            {
               u += DQ0[dx][qy] * Bt[dy][qy];
               v += DQ1[dx][qy] * Gt[dy][qy];
            }
            Y(dx,dy,e) += (u + v);
         }
      }
   });
}

// PA Diffusion Apply 3D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void PADiffusionApply3D(const int NE,
                               const bool symmetric,
                               const Array<real_t> &b,
                               const Array<real_t> &g,
                               const Array<real_t> &bt,
                               const Array<real_t> &gt,
                               const Vector &d_,
                               const Vector &x_,
                               Vector &y_,
                               int d1d = 0, int q1d = 0)
{
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   MFEM_VERIFY(D1D <= DeviceDofQuadLimits::Get().MAX_D1D, "");
   MFEM_VERIFY(Q1D <= DeviceDofQuadLimits::Get().MAX_Q1D, "");
   auto B = Reshape(b.Read(), Q1D, D1D);
   auto G = Reshape(g.Read(), Q1D, D1D);
   auto Bt = Reshape(bt.Read(), D1D, Q1D);
   auto Gt = Reshape(gt.Read(), D1D, Q1D);
   auto D = Reshape(d_.Read(), Q1D*Q1D*Q1D, symmetric ? 6 : 9, NE);
   auto X = Reshape(x_.Read(), D1D, D1D, D1D, NE);
   auto Y = Reshape(y_.ReadWrite(), D1D, D1D, D1D, NE);
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int max_D1D = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      constexpr int max_Q1D = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      real_t grad[max_Q1D][max_Q1D][max_Q1D][3];
      for (int qz = 0; qz < Q1D; ++qz)
      {
         for (int qy = 0; qy < Q1D; ++qy)
         {
            for (int qx = 0; qx < Q1D; ++qx)
            {
               grad[qz][qy][qx][0] = 0.0;
               grad[qz][qy][qx][1] = 0.0;
               grad[qz][qy][qx][2] = 0.0;
            }
         }
      }
      for (int dz = 0; dz < D1D; ++dz)
      {
         real_t gradXY[max_Q1D][max_Q1D][3];
         for (int qy = 0; qy < Q1D; ++qy)
         {
            for (int qx = 0; qx < Q1D; ++qx)
            {
               gradXY[qy][qx][0] = 0.0;
               gradXY[qy][qx][1] = 0.0;
               gradXY[qy][qx][2] = 0.0;
            }
         }
         for (int dy = 0; dy < D1D; ++dy)
         {
            real_t gradX[max_Q1D][2];
            for (int qx = 0; qx < Q1D; ++qx)
            {
               gradX[qx][0] = 0.0;
               gradX[qx][1] = 0.0;
            }
            for (int dx = 0; dx < D1D; ++dx)
            {
               const real_t s = X(dx,dy,dz,e);
               for (int qx = 0; qx < Q1D; ++qx)
               {
                  gradX[qx][0] += s * B(qx,dx);
                  gradX[qx][1] += s * G(qx,dx);
               }
            }
            for (int qy = 0; qy < Q1D; ++qy)
            {
               const real_t wy  = B(qy,dy);
               const real_t wDy = G(qy,dy);
               for (int qx = 0; qx < Q1D; ++qx)
               {
                  const real_t wx  = gradX[qx][0];
                  const real_t wDx = gradX[qx][1];
                  gradXY[qy][qx][0] += wDx * wy;
                  gradXY[qy][qx][1] += wx  * wDy;
                  gradXY[qy][qx][2] += wx  * wy;
               }
            }
         }
         for (int qz = 0; qz < Q1D; ++qz)
         {
            const real_t wz  = B(qz,dz);
            const real_t wDz = G(qz,dz);
            for (int qy = 0; qy < Q1D; ++qy)
            {
               for (int qx = 0; qx < Q1D; ++qx)
               {
                  grad[qz][qy][qx][0] += gradXY[qy][qx][0] * wz;
                  grad[qz][qy][qx][1] += gradXY[qy][qx][1] * wz;
                  grad[qz][qy][qx][2] += gradXY[qy][qx][2] * wDz;
               }
            }
         }
      }
      // Calculate Dxyz, xDyz, xyDz in plane
      for (int qz = 0; qz < Q1D; ++qz)
      {
         for (int qy = 0; qy < Q1D; ++qy)
         {
            for (int qx = 0; qx < Q1D; ++qx)
            {
               const int q = qx + (qy + qz * Q1D) * Q1D;
               const real_t O11 = D(q,0,e);
               const real_t O12 = D(q,1,e);
               const real_t O13 = D(q,2,e);
               const real_t O21 = symmetric ? O12 : D(q,3,e);
               const real_t O22 = symmetric ? D(q,3,e) : D(q,4,e);
               const real_t O23 = symmetric ? D(q,4,e) : D(q,5,e);
               const real_t O31 = symmetric ? O13 : D(q,6,e);
               const real_t O32 = symmetric ? O23 : D(q,7,e);
               const real_t O33 = symmetric ? D(q,5,e) : D(q,8,e);
               const real_t gradX = grad[qz][qy][qx][0];
               const real_t gradY = grad[qz][qy][qx][1];
               const real_t gradZ = grad[qz][qy][qx][2];
               grad[qz][qy][qx][0] = (O11*gradX)+(O12*gradY)+(O13*gradZ);
               grad[qz][qy][qx][1] = (O21*gradX)+(O22*gradY)+(O23*gradZ);
               grad[qz][qy][qx][2] = (O31*gradX)+(O32*gradY)+(O33*gradZ);
            }
         }
      }
      for (int qz = 0; qz < Q1D; ++qz)
      {
         real_t gradXY[max_D1D][max_D1D][3];
         for (int dy = 0; dy < D1D; ++dy)
         {
            for (int dx = 0; dx < D1D; ++dx)
            {
               gradXY[dy][dx][0] = 0;
               gradXY[dy][dx][1] = 0;
               gradXY[dy][dx][2] = 0;
            }
         }
         for (int qy = 0; qy < Q1D; ++qy)
         {
            real_t gradX[max_D1D][3];
            for (int dx = 0; dx < D1D; ++dx)
            {
               gradX[dx][0] = 0;
               gradX[dx][1] = 0;
               gradX[dx][2] = 0;
            }
            for (int qx = 0; qx < Q1D; ++qx)
            {
               const real_t gX = grad[qz][qy][qx][0];
               const real_t gY = grad[qz][qy][qx][1];
               const real_t gZ = grad[qz][qy][qx][2];
               for (int dx = 0; dx < D1D; ++dx)
               {
                  const real_t wx  = Bt(dx,qx);
                  const real_t wDx = Gt(dx,qx);
                  gradX[dx][0] += gX * wDx;
                  gradX[dx][1] += gY * wx;
                  gradX[dx][2] += gZ * wx;
               }
            }
            for (int dy = 0; dy < D1D; ++dy)
            {
               const real_t wy  = Bt(dy,qy);
               const real_t wDy = Gt(dy,qy);
               for (int dx = 0; dx < D1D; ++dx)
               {
                  gradXY[dy][dx][0] += gradX[dx][0] * wy;
                  gradXY[dy][dx][1] += gradX[dx][1] * wDy;
                  gradXY[dy][dx][2] += gradX[dx][2] * wy;
               }
            }
         }
         for (int dz = 0; dz < D1D; ++dz)
         {
            const real_t wz  = Bt(dz,qz);
            const real_t wDz = Gt(dz,qz);
            for (int dy = 0; dy < D1D; ++dy)
            {
               for (int dx = 0; dx < D1D; ++dx)
               {
                  Y(dx,dy,dz,e) +=
                     ((gradXY[dy][dx][0] * wz) +
                      (gradXY[dy][dx][1] * wz) +
                      (gradXY[dy][dx][2] * wDz));
               }
            }
         }
      }
   });
}

namespace pa_diff_host
{

template <int D, int Q>
inline bool IsCentrosymmetric(const real_t *b_)
{
   const real_t tol = (sizeof(real_t) == 4) ? real_t(1e-5) : real_t(1e-12);
   for (int d = 0; d < D; ++d)
   {
      for (int q = 0; q < Q; ++q)
      {
         const real_t a = b_[q + Q * d];
         const real_t c = b_[(Q - 1 - q) + Q * (D - 1 - d)];
         const real_t diff = std::abs(a - c);
         const real_t scale = real_t(1.0) + std::abs(a) + std::abs(c);
         if (!(diff <= tol * scale)) { return false; }
      }
   }
   return true;
}

template <int D, int Q>
inline bool IsAntiCentrosymmetric(const real_t *g_)
{
   const real_t tol = (sizeof(real_t) == 4) ? real_t(1e-5) : real_t(1e-12);
   for (int d = 0; d < D; ++d)
   {
      for (int q = 0; q < Q; ++q)
      {
         const real_t a = g_[q + Q * d];
         const real_t c = g_[(Q - 1 - q) + Q * (D - 1 - d)];
         const real_t diff = std::abs(a + c);
         const real_t scale = real_t(1.0) + std::abs(a) + std::abs(c);
         if (!(diff <= tol * scale)) { return false; }
      }
   }
   return true;
}

template <int IN, int OUT>
struct HalfBasisEO
{
   static constexpr int H_IN = IN / 2;
   static constexpr int H_OUT = OUT / 2;
   static constexpr bool IN_ODD = (IN & 1) != 0;
   static constexpr bool OUT_ODD = (OUT & 1) != 0;

   real_t be[H_OUT > 0 ? H_OUT : 1][H_IN > 0 ? H_IN : 1];
   real_t bo[H_OUT > 0 ? H_OUT : 1][H_IN > 0 ? H_IN : 1];
   real_t mid_in[H_OUT > 0 ? H_OUT : 1];
   real_t mid_out[H_IN > 0 ? H_IN : 1];
   real_t mid_both;
};

template <int IN, int OUT, typename Fn>
inline HalfBasisEO<IN, OUT> BuildHalfBasis(Fn &&entry)
{
   HalfBasisEO<IN, OUT> hb{};
   constexpr int H_IN = HalfBasisEO<IN, OUT>::H_IN;
   constexpr int H_OUT = HalfBasisEO<IN, OUT>::H_OUT;
   constexpr bool IN_ODD = HalfBasisEO<IN, OUT>::IN_ODD;
   constexpr bool OUT_ODD = HalfBasisEO<IN, OUT>::OUT_ODD;

   if constexpr (H_OUT > 0 && H_IN > 0)
   {
      for (int q = 0; q < H_OUT; ++q)
      {
         for (int k = 0; k < H_IN; ++k)
         {
            const real_t a = entry(q, k);
            const real_t c = entry(q, IN - 1 - k);
            hb.be[q][k] = real_t(0.5) * (a + c);
            hb.bo[q][k] = real_t(0.5) * (a - c);
         }
      }
   }
   if constexpr (IN_ODD && H_OUT > 0)
   {
      for (int q = 0; q < H_OUT; ++q)
      {
         hb.mid_in[q] = entry(q, H_IN);
      }
   }
   if constexpr (OUT_ODD && H_IN > 0)
   {
      for (int k = 0; k < H_IN; ++k)
      {
         hb.mid_out[k] = entry(H_OUT, k);
      }
   }
   if constexpr (IN_ODD && OUT_ODD)
   {
      hb.mid_both = entry(H_OUT, H_IN);
   }
   return hb;
}

template <int IN, int OUT, int V, bool ANTI, bool ADD = false>
inline void ContractVecEO(const HalfBasisEO<IN, OUT> &hb,
                          const real_t *in,
                          real_t *out)
{
   constexpr int H_IN = HalfBasisEO<IN, OUT>::H_IN;
   constexpr int H_OUT = HalfBasisEO<IN, OUT>::H_OUT;
   constexpr bool IN_ODD = HalfBasisEO<IN, OUT>::IN_ODD;
   constexpr bool OUT_ODD = HalfBasisEO<IN, OUT>::OUT_ODD;

   real_t xe[H_IN > 0 ? H_IN : 1][V];
   real_t xo[H_IN > 0 ? H_IN : 1][V];
   if constexpr (H_IN > 0)
   {
      for (int k = 0; k < H_IN; ++k)
      {
         const real_t *p0 = in + k * V;
         const real_t *p1 = in + (IN - 1 - k) * V;
         for (int v = 0; v < V; ++v)
         {
            xe[k][v] = p0[v] + p1[v];
            xo[k][v] = p0[v] - p1[v];
         }
      }
   }
   if constexpr (H_OUT > 0)
   {
      for (int q = 0; q < H_OUT; ++q)
      {
         real_t ye[V];
         real_t yo[V];
         if constexpr (IN_ODD)
         {
            const real_t wm = hb.mid_in[q];
            const real_t *pm = in + H_IN * V;
            for (int v = 0; v < V; ++v)
            {
               ye[v] = wm * pm[v];
               yo[v] = real_t(0.0);
            }
         }
         else
         {
            for (int v = 0; v < V; ++v)
            {
               ye[v] = real_t(0.0);
               yo[v] = real_t(0.0);
            }
         }
         if constexpr (H_IN > 0)
         {
            for (int k = 0; k < H_IN; ++k)
            {
               const real_t we = hb.be[q][k];
               const real_t wo = hb.bo[q][k];
               for (int v = 0; v < V; ++v)
               {
                  ye[v] += we * xe[k][v];
                  yo[v] += wo * xo[k][v];
               }
            }
         }
         real_t *o0 = out + q * V;
         real_t *o1 = out + (OUT - 1 - q) * V;
         for (int v = 0; v < V; ++v)
         {
            const real_t r0 = ye[v] + yo[v];
            const real_t r1 = ANTI ? (yo[v] - ye[v]) : (ye[v] - yo[v]);
            if constexpr (ADD)
            {
               o0[v] += r0;
               o1[v] += r1;
            }
            else
            {
               o0[v] = r0;
               o1[v] = r1;
            }
         }
      }
   }
   if constexpr (OUT_ODD)
   {
      real_t yc[V];
      if constexpr (!ANTI && IN_ODD)
      {
         const real_t wm = hb.mid_both;
         const real_t *pm = in + H_IN * V;
         for (int v = 0; v < V; ++v)
         {
            yc[v] = wm * pm[v];
         }
      }
      else
      {
         for (int v = 0; v < V; ++v)
         {
            yc[v] = real_t(0.0);
         }
      }
      if constexpr (H_IN > 0)
      {
         for (int k = 0; k < H_IN; ++k)
         {
            const real_t wm = hb.mid_out[k];
            for (int v = 0; v < V; ++v)
            {
               yc[v] += wm * (ANTI ? xo[k][v] : xe[k][v]);
            }
         }
      }
      real_t *oc = out + H_OUT * V;
      for (int v = 0; v < V; ++v)
      {
         if constexpr (ADD) { oc[v] += yc[v]; }
         else { oc[v] = yc[v]; }
      }
   }
}

template <int IN, int OUT, int V, bool ADD = false>
inline void ContractVecGen(const real_t (&m)[OUT][IN],
                           const real_t *in,
                           real_t *out)
{
   for (int q = 0; q < OUT; ++q)
   {
      real_t acc[V];
      const real_t w0 = m[q][0];
      for (int v = 0; v < V; ++v)
      {
         acc[v] = w0 * in[v];
      }
      for (int d = 1; d < IN; ++d)
      {
         const real_t wd = m[q][d];
         const real_t *pd = in + d * V;
         for (int v = 0; v < V; ++v)
         {
            acc[v] += wd * pd[v];
         }
      }
      real_t *oq = out + q * V;
      for (int v = 0; v < V; ++v)
      {
         if constexpr (ADD) { oq[v] += acc[v]; }
         else { oq[v] = acc[v]; }
      }
   }
}

template <int T_D1D, int T_Q1D, bool SYMM>
inline void ApplyMetric3x3(const real_t *de,
                           real_t *gxp, real_t *gyp, real_t *gzp)
{
   constexpr int QQQ = T_Q1D * T_Q1D * T_Q1D;
   if constexpr (SYMM)
   {
      const real_t *d0 = de + 0 * QQQ;
      const real_t *d1 = de + 1 * QQQ;
      const real_t *d2 = de + 2 * QQQ;
      const real_t *d3 = de + 3 * QQQ;
      const real_t *d4 = de + 4 * QQQ;
      const real_t *d5 = de + 5 * QQQ;
      for (int q = 0; q < QQQ; ++q)
      {
         const real_t u = gxp[q];
         const real_t v = gyp[q];
         const real_t w = gzp[q];
         const real_t O11 = d0[q];
         const real_t O12 = d1[q];
         const real_t O13 = d2[q];
         const real_t O22 = d3[q];
         const real_t O23 = d4[q];
         const real_t O33 = d5[q];
         gxp[q] = O11 * u + O12 * v + O13 * w;
         gyp[q] = O12 * u + O22 * v + O23 * w;
         gzp[q] = O13 * u + O23 * v + O33 * w;
      }
   }
   else
   {
      const real_t *d0 = de + 0 * QQQ;
      const real_t *d1 = de + 1 * QQQ;
      const real_t *d2 = de + 2 * QQQ;
      const real_t *d3 = de + 3 * QQQ;
      const real_t *d4 = de + 4 * QQQ;
      const real_t *d5 = de + 5 * QQQ;
      const real_t *d6 = de + 6 * QQQ;
      const real_t *d7 = de + 7 * QQQ;
      const real_t *d8 = de + 8 * QQQ;
      for (int q = 0; q < QQQ; ++q)
      {
         const real_t u = gxp[q];
         const real_t v = gyp[q];
         const real_t w = gzp[q];
         gxp[q] = d0[q] * u + d1[q] * v + d2[q] * w;
         gyp[q] = d3[q] * u + d4[q] * v + d5[q] * w;
         gzp[q] = d6[q] * u + d7[q] * v + d8[q] * w;
      }
   }
}

template <int T_D1D, int T_Q1D, bool SYMM>
inline void ApplyElemDiffEO(const int e,
                            const HalfBasisEO<T_D1D, T_Q1D> &bf,
                            const HalfBasisEO<T_D1D, T_Q1D> &gf,
                            const HalfBasisEO<T_Q1D, T_D1D> &bt,
                            const HalfBasisEO<T_Q1D, T_D1D> &gt,
                            const real_t *d_,
                            const real_t *x_,
                            real_t *y_)
{
   constexpr int DD = T_D1D * T_D1D;
   constexpr int QQ = T_Q1D * T_Q1D;
   constexpr int DDD = DD * T_D1D;
   constexpr int QQQ = QQ * T_Q1D;
   constexpr int NCOMP = SYMM ? 6 : 9;

   const real_t *xe = x_ + static_cast<size_t>(e) * DDD;
   const real_t *de = d_ + static_cast<size_t>(e) * QQQ * NCOMP;
   real_t *ye = y_ + static_cast<size_t>(e) * DDD;

   real_t buf0[T_D1D][QQ];
   real_t buf1[T_D1D][QQ];
   real_t buf2[T_D1D][QQ];

   // Stages 1+2: X (B, G) and Y (B, G) per dz slice
   for (int dz = 0; dz < T_D1D; ++dz)
   {
      const real_t *xz = xe + dz * DD;
      real_t xt[T_D1D][T_D1D];
      for (int dx = 0; dx < T_D1D; ++dx)
      {
         for (int dy = 0; dy < T_D1D; ++dy)
         {
            xt[dx][dy] = xz[dx + T_D1D * dy];
         }
      }
      real_t sb[T_Q1D][T_D1D];
      real_t sg[T_Q1D][T_D1D];
      ContractVecEO<T_D1D, T_Q1D, T_D1D, false>(bf, &xt[0][0], &sb[0][0]);
      ContractVecEO<T_D1D, T_Q1D, T_D1D, true>(gf, &xt[0][0], &sg[0][0]);

      real_t sbt[T_D1D][T_Q1D];
      real_t sgt[T_D1D][T_Q1D];
      for (int dy = 0; dy < T_D1D; ++dy)
      {
         for (int qx = 0; qx < T_Q1D; ++qx)
         {
            sbt[dy][qx] = sb[qx][dy];
            sgt[dy][qx] = sg[qx][dy];
         }
      }
      ContractVecEO<T_D1D, T_Q1D, T_Q1D, false>(bf, &sgt[0][0], buf0[dz]);
      ContractVecEO<T_D1D, T_Q1D, T_Q1D, true>(gf, &sbt[0][0], buf1[dz]);
      ContractVecEO<T_D1D, T_Q1D, T_Q1D, false>(bf, &sbt[0][0], buf2[dz]);
   }

   // Stage 3: Z-fwd over V = Q1D*Q1D contiguous stride-1
   real_t gx[T_Q1D][QQ];
   real_t gy[T_Q1D][QQ];
   real_t gz[T_Q1D][QQ];
   ContractVecEO<T_D1D, T_Q1D, QQ, false>(bf, &buf0[0][0], &gx[0][0]);
   ContractVecEO<T_D1D, T_Q1D, QQ, false>(bf, &buf1[0][0], &gy[0][0]);
   ContractVecEO<T_D1D, T_Q1D, QQ, true>(gf, &buf2[0][0], &gz[0][0]);

   // Pointwise 3x3 metric over all Q1D^3 contiguous quadrature points
   ApplyMetric3x3<T_D1D, T_Q1D, SYMM>(de, &gx[0][0], &gy[0][0], &gz[0][0]);

   // Stage 4: Z-bwd over V = Q1D*Q1D contiguous stride-1
   ContractVecEO<T_Q1D, T_D1D, QQ, false>(bt, &gx[0][0], &buf0[0][0]);
   ContractVecEO<T_Q1D, T_D1D, QQ, false>(bt, &gy[0][0], &buf1[0][0]);
   ContractVecEO<T_Q1D, T_D1D, QQ, true>(gt, &gz[0][0], &buf2[0][0]);

   // Stages 5+6: merged Y-bwd (G_y^T z1 + B_y^T z2) and X-bwd -> accumulate Y
   for (int dz = 0; dz < T_D1D; ++dz)
   {
      real_t sy0[T_D1D][T_Q1D];
      real_t sy12[T_D1D][T_Q1D];
      ContractVecEO<T_Q1D, T_D1D, T_Q1D, false, false>(bt, buf0[dz], &sy0[0][0]);
      ContractVecEO<T_Q1D, T_D1D, T_Q1D, true, false>(gt, buf1[dz], &sy12[0][0]);
      ContractVecEO<T_Q1D, T_D1D, T_Q1D, false, true>(bt, buf2[dz], &sy12[0][0]);

      real_t t0[T_Q1D][T_D1D];
      real_t t12[T_Q1D][T_D1D];
      for (int qx = 0; qx < T_Q1D; ++qx)
      {
         for (int dy = 0; dy < T_D1D; ++dy)
         {
            t0[qx][dy] = sy0[dy][qx];
            t12[qx][dy] = sy12[dy][qx];
         }
      }
      real_t out_t[T_D1D][T_D1D];
      ContractVecEO<T_Q1D, T_D1D, T_D1D, true, false>(gt, &t0[0][0], &out_t[0][0]);
      ContractVecEO<T_Q1D, T_D1D, T_D1D, false, true>(bt, &t12[0][0], &out_t[0][0]);

      real_t *yz = ye + dz * DD;
      for (int dy = 0; dy < T_D1D; ++dy)
      {
         for (int dx = 0; dx < T_D1D; ++dx)
         {
            yz[dx + T_D1D * dy] += out_t[dx][dy];
         }
      }
   }
}

template <int T_D1D, int T_Q1D, bool SYMM>
inline void ApplyElemDiffGen(const int e,
                             const real_t (&B)[T_Q1D][T_D1D],
                             const real_t (&G)[T_Q1D][T_D1D],
                             const real_t (&Bt)[T_D1D][T_Q1D],
                             const real_t (&Gt)[T_D1D][T_Q1D],
                             const real_t *d_,
                             const real_t *x_,
                             real_t *y_)
{
   constexpr int DD = T_D1D * T_D1D;
   constexpr int QQ = T_Q1D * T_Q1D;
   constexpr int DDD = DD * T_D1D;
   constexpr int QQQ = QQ * T_Q1D;
   constexpr int NCOMP = SYMM ? 6 : 9;

   const real_t *xe = x_ + static_cast<size_t>(e) * DDD;
   const real_t *de = d_ + static_cast<size_t>(e) * QQQ * NCOMP;
   real_t *ye = y_ + static_cast<size_t>(e) * DDD;

   real_t buf0[T_D1D][QQ];
   real_t buf1[T_D1D][QQ];
   real_t buf2[T_D1D][QQ];

   for (int dz = 0; dz < T_D1D; ++dz)
   {
      const real_t *xz = xe + dz * DD;
      real_t xt[T_D1D][T_D1D];
      for (int dx = 0; dx < T_D1D; ++dx)
      {
         for (int dy = 0; dy < T_D1D; ++dy)
         {
            xt[dx][dy] = xz[dx + T_D1D * dy];
         }
      }
      real_t sb[T_Q1D][T_D1D];
      real_t sg[T_Q1D][T_D1D];
      ContractVecGen<T_D1D, T_Q1D, T_D1D>(B, &xt[0][0], &sb[0][0]);
      ContractVecGen<T_D1D, T_Q1D, T_D1D>(G, &xt[0][0], &sg[0][0]);

      real_t sbt[T_D1D][T_Q1D];
      real_t sgt[T_D1D][T_Q1D];
      for (int dy = 0; dy < T_D1D; ++dy)
      {
         for (int qx = 0; qx < T_Q1D; ++qx)
         {
            sbt[dy][qx] = sb[qx][dy];
            sgt[dy][qx] = sg[qx][dy];
         }
      }
      ContractVecGen<T_D1D, T_Q1D, T_Q1D>(B, &sgt[0][0], buf0[dz]);
      ContractVecGen<T_D1D, T_Q1D, T_Q1D>(G, &sbt[0][0], buf1[dz]);
      ContractVecGen<T_D1D, T_Q1D, T_Q1D>(B, &sbt[0][0], buf2[dz]);
   }

   real_t gx[T_Q1D][QQ];
   real_t gy[T_Q1D][QQ];
   real_t gz[T_Q1D][QQ];
   ContractVecGen<T_D1D, T_Q1D, QQ>(B, &buf0[0][0], &gx[0][0]);
   ContractVecGen<T_D1D, T_Q1D, QQ>(B, &buf1[0][0], &gy[0][0]);
   ContractVecGen<T_D1D, T_Q1D, QQ>(G, &buf2[0][0], &gz[0][0]);

   ApplyMetric3x3<T_D1D, T_Q1D, SYMM>(de, &gx[0][0], &gy[0][0], &gz[0][0]);

   ContractVecGen<T_Q1D, T_D1D, QQ>(Bt, &gx[0][0], &buf0[0][0]);
   ContractVecGen<T_Q1D, T_D1D, QQ>(Bt, &gy[0][0], &buf1[0][0]);
   ContractVecGen<T_Q1D, T_D1D, QQ>(Gt, &gz[0][0], &buf2[0][0]);

   for (int dz = 0; dz < T_D1D; ++dz)
   {
      real_t sy0[T_D1D][T_Q1D];
      real_t sy12[T_D1D][T_Q1D];
      ContractVecGen<T_Q1D, T_D1D, T_Q1D, false>(Bt, buf0[dz], &sy0[0][0]);
      ContractVecGen<T_Q1D, T_D1D, T_Q1D, false>(Gt, buf1[dz], &sy12[0][0]);
      ContractVecGen<T_Q1D, T_D1D, T_Q1D, true>(Bt, buf2[dz], &sy12[0][0]);

      real_t t0[T_Q1D][T_D1D];
      real_t t12[T_Q1D][T_D1D];
      for (int qx = 0; qx < T_Q1D; ++qx)
      {
         for (int dy = 0; dy < T_D1D; ++dy)
         {
            t0[qx][dy] = sy0[dy][qx];
            t12[qx][dy] = sy12[dy][qx];
         }
      }
      real_t out_t[T_D1D][T_D1D];
      ContractVecGen<T_Q1D, T_D1D, T_D1D, false>(Gt, &t0[0][0], &out_t[0][0]);
      ContractVecGen<T_Q1D, T_D1D, T_D1D, true>(Bt, &t12[0][0], &out_t[0][0]);

      real_t *yz = ye + dz * DD;
      for (int dy = 0; dy < T_D1D; ++dy)
      {
         for (int dx = 0; dx < T_D1D; ++dx)
         {
            yz[dx + T_D1D * dy] += out_t[dx][dy];
         }
      }
   }
}

template <int T_D1D, int T_Q1D, bool SYMM>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline void HostPADiffusionApply3D_EO(const int NE,
                                      const HalfBasisEO<T_D1D, T_Q1D> &bf,
                                      const HalfBasisEO<T_D1D, T_Q1D> &gf,
                                      const HalfBasisEO<T_Q1D, T_D1D> &bt,
                                      const HalfBasisEO<T_Q1D, T_D1D> &gt,
                                      const real_t *d_,
                                      const real_t *x_,
                                      real_t *y_)
{
#if (defined(__GNUC__) || defined(__clang__)) && !defined(MFEM_DEVICE_COMPILE)
   if constexpr (T_D1D == 4 && T_Q1D == 4)
   {
      using v4r = real_t __attribute__((vector_size(4 * sizeof(real_t))));
      auto load4 = [](const real_t *p) -> v4r
      {
         v4r r;
         std::memcpy(&r, p, sizeof(r));
         return r;
      };
      auto add4 = [](real_t *p, v4r v)
      {
         v4r cur;
         std::memcpy(&cur, p, sizeof(cur));
         cur = cur + v;
         std::memcpy(p, &cur, sizeof(cur));
      };
      auto splat4 = [](real_t s) -> v4r { return v4r{s, s, s, s}; };
      auto tr4 = [](v4r a0, v4r a1, v4r a2, v4r a3,
                    v4r &b0, v4r &b1, v4r &b2, v4r &b3)
      {
#if defined(__clang__)
         v4r t0 = __builtin_shufflevector(a0, a1, 0, 4, 2, 6);
         v4r t1 = __builtin_shufflevector(a0, a1, 1, 5, 3, 7);
         v4r t2 = __builtin_shufflevector(a2, a3, 0, 4, 2, 6);
         v4r t3 = __builtin_shufflevector(a2, a3, 1, 5, 3, 7);
         b0 = __builtin_shufflevector(t0, t2, 0, 1, 4, 5);
         b1 = __builtin_shufflevector(t1, t3, 0, 1, 4, 5);
         b2 = __builtin_shufflevector(t0, t2, 2, 3, 6, 7);
         b3 = __builtin_shufflevector(t1, t3, 2, 3, 6, 7);
#else
         using idx_t = std::conditional_t<sizeof(real_t) == 8, long long, int>;
         using v4i = idx_t __attribute__((vector_size(4 * sizeof(idx_t))));
         v4r t0 = __builtin_shuffle(a0, a1, v4i{0, 4, 2, 6});
         v4r t1 = __builtin_shuffle(a0, a1, v4i{1, 5, 3, 7});
         v4r t2 = __builtin_shuffle(a2, a3, v4i{0, 4, 2, 6});
         v4r t3 = __builtin_shuffle(a2, a3, v4i{1, 5, 3, 7});
         b0 = __builtin_shuffle(t0, t2, v4i{0, 1, 4, 5});
         b1 = __builtin_shuffle(t1, t3, v4i{0, 1, 4, 5});
         b2 = __builtin_shuffle(t0, t2, v4i{2, 3, 6, 7});
         b3 = __builtin_shuffle(t1, t3, v4i{2, 3, 6, 7});
#endif
      };
      struct EO4V { v4r e00, e01, e10, e11, o00, o01, o10, o11; };
      auto mk_eo = [&](const HalfBasisEO<4, 4> &h) -> EO4V
      {
         return {
            splat4(h.be[0][0]), splat4(h.be[0][1]),
            splat4(h.be[1][0]), splat4(h.be[1][1]),
            splat4(h.bo[0][0]), splat4(h.bo[0][1]),
            splat4(h.bo[1][0]), splat4(h.bo[1][1])
         };
      };
      const EO4V vbf = mk_eo(bf), vgf = mk_eo(gf);
      const EO4V vbt = mk_eo(bt), vgt = mk_eo(gt);
      auto eo4_sym = [](const EO4V &m, v4r x0, v4r x1, v4r x2, v4r x3,
                        v4r &y0, v4r &y1, v4r &y2, v4r &y3)
      {
         v4r xe0 = x0 + x3, xo0 = x0 - x3;
         v4r xe1 = x1 + x2, xo1 = x1 - x2;
         v4r ye0 = xe0 * m.e00 + xe1 * m.e01;
         v4r yo0 = xo0 * m.o00 + xo1 * m.o01;
         v4r ye1 = xe0 * m.e10 + xe1 * m.e11;
         v4r yo1 = xo0 * m.o10 + xo1 * m.o11;
         y0 = ye0 + yo0;
         y1 = ye1 + yo1;
         y2 = ye1 - yo1;
         y3 = ye0 - yo0;
      };
      auto eo4_anti = [](const EO4V &m, v4r x0, v4r x1, v4r x2, v4r x3,
                         v4r &y0, v4r &y1, v4r &y2, v4r &y3)
      {
         v4r xe0 = x0 + x3, xo0 = x0 - x3;
         v4r xe1 = x1 + x2, xo1 = x1 - x2;
         v4r ye0 = xe0 * m.e00 + xe1 * m.e01;
         v4r yo0 = xo0 * m.o00 + xo1 * m.o01;
         v4r ye1 = xe0 * m.e10 + xe1 * m.e11;
         v4r yo1 = xo0 * m.o10 + xo1 * m.o11;
         y0 = ye0 + yo0;
         y1 = ye1 + yo1;
         y2 = yo1 - ye1;
         y3 = yo0 - ye0;
      };
      constexpr size_t NCOMP = SYMM ? 6 : 9;
      auto run_elem = [&](int e)
      {
         const real_t *xe = x_ + static_cast<size_t>(e) * 64;
         const real_t *de = d_ + static_cast<size_t>(e) * (64 * NCOMP);
         real_t *ye = y_ + static_cast<size_t>(e) * 64;
         v4r buf0[16], buf1[16], buf2[16];
         for (int dz = 0; dz < 4; ++dz)
         {
            const real_t *xz = xe + dz * 16;
            v4r c0, c1, c2, c3, g0, g1, g2, g3, b0, b1, b2, b3;
            tr4(load4(xz), load4(xz + 4), load4(xz + 8), load4(xz + 12),
                c0, c1, c2, c3);
            eo4_anti(vgf, c0, c1, c2, c3, g0, g1, g2, g3);
            eo4_sym(vbf, c0, c1, c2, c3, b0, b1, b2, b3);
            v4r rg0, rg1, rg2, rg3, rb0, rb1, rb2, rb3;
            tr4(g0, g1, g2, g3, rg0, rg1, rg2, rg3);
            tr4(b0, b1, b2, b3, rb0, rb1, rb2, rb3);
            const int bo = dz * 4;
            eo4_sym(vbf, rg0, rg1, rg2, rg3,
                    buf0[bo], buf0[bo + 1], buf0[bo + 2], buf0[bo + 3]);
            eo4_anti(vgf, rb0, rb1, rb2, rb3,
                     buf1[bo], buf1[bo + 1], buf1[bo + 2], buf1[bo + 3]);
            eo4_sym(vbf, rb0, rb1, rb2, rb3,
                    buf2[bo], buf2[bo + 1], buf2[bo + 2], buf2[bo + 3]);
         }
         for (int qy = 0; qy < 4; ++qy)
         {
            v4r gx[4], gy[4], gz[4], p0[4], p1[4], p2[4];
            eo4_sym(vbf, buf0[qy], buf0[4 + qy], buf0[8 + qy], buf0[12 + qy],
                    gx[0], gx[1], gx[2], gx[3]);
            eo4_sym(vbf, buf1[qy], buf1[4 + qy], buf1[8 + qy], buf1[12 + qy],
                    gy[0], gy[1], gy[2], gy[3]);
            eo4_anti(vgf, buf2[qy], buf2[4 + qy], buf2[8 + qy], buf2[12 + qy],
                     gz[0], gz[1], gz[2], gz[3]);
            for (int qz = 0; qz < 4; ++qz)
            {
               const int q = qz * 16 + qy * 4;
               if constexpr (SYMM)
               {
                  const v4r o11 = load4(de + q);
                  const v4r o12 = load4(de + q + 64);
                  const v4r o13 = load4(de + q + 128);
                  const v4r o22 = load4(de + q + 192);
                  const v4r o23 = load4(de + q + 256);
                  const v4r o33 = load4(de + q + 320);
                  p0[qz] = o11 * gx[qz] + o12 * gy[qz] + o13 * gz[qz];
                  p1[qz] = o12 * gx[qz] + o22 * gy[qz] + o23 * gz[qz];
                  p2[qz] = o13 * gx[qz] + o23 * gy[qz] + o33 * gz[qz];
               }
               else
               {
                  const v4r o11 = load4(de + q);
                  const v4r o12 = load4(de + q + 64);
                  const v4r o13 = load4(de + q + 128);
                  const v4r o21 = load4(de + q + 192);
                  const v4r o22 = load4(de + q + 256);
                  const v4r o23 = load4(de + q + 320);
                  const v4r o31 = load4(de + q + 384);
                  const v4r o32 = load4(de + q + 448);
                  const v4r o33 = load4(de + q + 512);
                  p0[qz] = o11 * gx[qz] + o12 * gy[qz] + o13 * gz[qz];
                  p1[qz] = o21 * gx[qz] + o22 * gy[qz] + o23 * gz[qz];
                  p2[qz] = o31 * gx[qz] + o32 * gy[qz] + o33 * gz[qz];
               }
            }
            eo4_sym(vbt, p0[0], p0[1], p0[2], p0[3],
                    buf0[qy], buf0[4 + qy], buf0[8 + qy], buf0[12 + qy]);
            eo4_sym(vbt, p1[0], p1[1], p1[2], p1[3],
                    buf1[qy], buf1[4 + qy], buf1[8 + qy], buf1[12 + qy]);
            eo4_anti(vgt, p2[0], p2[1], p2[2], p2[3],
                     buf2[qy], buf2[4 + qy], buf2[8 + qy], buf2[12 + qy]);
         }
         for (int dz = 0; dz < 4; ++dz)
         {
            const int bo = dz * 4;
            v4r y0, y1, y2, y3, a0, a1, a2, a3, b0, b1, b2, b3;
            eo4_sym(vbt, buf0[bo], buf0[bo + 1], buf0[bo + 2], buf0[bo + 3],
                    y0, y1, y2, y3);
            eo4_anti(vgt, buf1[bo], buf1[bo + 1], buf1[bo + 2], buf1[bo + 3],
                     a0, a1, a2, a3);
            eo4_sym(vbt, buf2[bo], buf2[bo + 1], buf2[bo + 2], buf2[bo + 3],
                    b0, b1, b2, b3);
            v4r c0, c1, c2, c3, d0, d1, d2, d3;
            v4r x0, x1, x2, x3, z0, z1, z2, z3, r0, r1, r2, r3;
            tr4(y0, y1, y2, y3, c0, c1, c2, c3);
            tr4(a0 + b0, a1 + b1, a2 + b2, a3 + b3, d0, d1, d2, d3);
            eo4_anti(vgt, c0, c1, c2, c3, x0, x1, x2, x3);
            eo4_sym(vbt, d0, d1, d2, d3, z0, z1, z2, z3);
            tr4(x0 + z0, x1 + z1, x2 + z2, x3 + z3, r0, r1, r2, r3);
            real_t *yz = ye + dz * 16;
            add4(yz, r0);
            add4(yz + 4, r1);
            add4(yz + 8, r2);
            add4(yz + 12, r3);
         }
      };
#if defined(MFEM_USE_OPENMP) || defined(MFEM_USE_RAJA)
      if (Device::Allows(Backend::OMP_MASK | Backend::RAJA_CPU))
      {
         ForallWrap<1>(true, NE, [=] MFEM_HOST_DEVICE (int) {}, run_elem);
         return;
      }
#endif
      for (int e = 0; e < NE; ++e) { run_elem(e); }
      return;
   }
#endif
#if defined(MFEM_USE_OPENMP) || defined(MFEM_USE_RAJA)
   if (Device::Allows(Backend::OMP_MASK | Backend::RAJA_CPU))
   {
      ForallWrap<1>(true, NE, [=] MFEM_HOST_DEVICE (int) {},
                    [=, &bf, &gf, &bt, &gt](int e)
      {
         ApplyElemDiffEO<T_D1D, T_Q1D, SYMM>(e, bf, gf, bt, gt, d_, x_, y_);
      });
      return;
   }
#endif
   for (int e = 0; e < NE; ++e)
   {
      ApplyElemDiffEO<T_D1D, T_Q1D, SYMM>(e, bf, gf, bt, gt, d_, x_, y_);
   }
}

template <int T_D1D, int T_Q1D, bool SYMM>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline void HostPADiffusionApply3D_Gen(const int NE,
                                       const real_t (&B)[T_Q1D][T_D1D],
                                       const real_t (&G)[T_Q1D][T_D1D],
                                       const real_t (&Bt)[T_D1D][T_Q1D],
                                       const real_t (&Gt)[T_D1D][T_Q1D],
                                       const real_t *d_,
                                       const real_t *x_,
                                       real_t *y_)
{
#if defined(MFEM_USE_OPENMP) || defined(MFEM_USE_RAJA)
   if (Device::Allows(Backend::OMP_MASK | Backend::RAJA_CPU))
   {
      ForallWrap<1>(true, NE, [=] MFEM_HOST_DEVICE (int) {},
                    [=, &B, &G, &Bt, &Gt](int e)
      {
         ApplyElemDiffGen<T_D1D, T_Q1D, SYMM>(e, B, G, Bt, Gt, d_, x_, y_);
      });
      return;
   }
#endif
   for (int e = 0; e < NE; ++e)
   {
      ApplyElemDiffGen<T_D1D, T_Q1D, SYMM>(e, B, G, Bt, Gt, d_, x_, y_);
   }
}

template <int T_D1D, int T_Q1D>
inline void HostPADiffusionApply3D(const int NE,
                                   const bool symmetric,
                                   const real_t *b_,
                                   const real_t *g_,
                                   const real_t *d_,
                                   const real_t *x_,
                                   real_t *y_)
{
   if (NE <= 0) { return; }
   if (IsCentrosymmetric<T_D1D, T_Q1D>(b_) &&
       IsAntiCentrosymmetric<T_D1D, T_Q1D>(g_))
   {
      const auto bf = BuildHalfBasis<T_D1D, T_Q1D>(
                         [b_](int q, int d) { return b_[q + T_Q1D * d]; });
      const auto gf = BuildHalfBasis<T_D1D, T_Q1D>(
                         [g_](int q, int d) { return g_[q + T_Q1D * d]; });
      const auto bt = BuildHalfBasis<T_Q1D, T_D1D>(
                         [b_](int d, int q) { return b_[q + T_Q1D * d]; });
      const auto gt = BuildHalfBasis<T_Q1D, T_D1D>(
                         [g_](int d, int q) { return g_[q + T_Q1D * d]; });
      if (symmetric)
      {
         HostPADiffusionApply3D_EO<T_D1D, T_Q1D, true>(
            NE, bf, gf, bt, gt, d_, x_, y_);
      }
      else
      {
         HostPADiffusionApply3D_EO<T_D1D, T_Q1D, false>(
            NE, bf, gf, bt, gt, d_, x_, y_);
      }
   }
   else
   {
      real_t B[T_Q1D][T_D1D], G[T_Q1D][T_D1D];
      real_t Bt[T_D1D][T_Q1D], Gt[T_D1D][T_Q1D];
      for (int d = 0; d < T_D1D; ++d)
      {
         for (int q = 0; q < T_Q1D; ++q)
         {
            const real_t bv = b_[q + T_Q1D * d];
            const real_t gv = g_[q + T_Q1D * d];
            B[q][d] = bv;
            Bt[d][q] = bv;
            G[q][d] = gv;
            Gt[d][q] = gv;
         }
      }
      if (symmetric)
      {
         HostPADiffusionApply3D_Gen<T_D1D, T_Q1D, true>(
            NE, B, G, Bt, Gt, d_, x_, y_);
      }
      else
      {
         HostPADiffusionApply3D_Gen<T_D1D, T_Q1D, false>(
            NE, B, G, Bt, Gt, d_, x_, y_);
      }
   }
}

} // namespace pa_diff_host

// Shared memory PA Diffusion Apply 3D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void SmemPADiffusionApply3D(const int NE,
                                   const bool symmetric,
                                   const Array<real_t> &b_,
                                   const Array<real_t> &g_,
                                   const Array<real_t> &,
                                   const Array<real_t> &,
                                   const Vector &d_,
                                   const Vector &x_,
                                   Vector &y_,
                                   const int d1d = 0,
                                   const int q1d = 0)
{
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   const int max_q1d = T_Q1D ? T_Q1D : DeviceDofQuadLimits::Get().MAX_Q1D;
   const int max_d1d = T_D1D ? T_D1D : DeviceDofQuadLimits::Get().MAX_D1D;
   MFEM_VERIFY(D1D <= max_d1d, "");
   MFEM_VERIFY(Q1D <= max_q1d, "");
   const auto b_ptr = b_.Read();
   const auto g_ptr = g_.Read();
   const auto d_ptr = d_.Read();
   const auto x_ptr = x_.Read();
   auto y_ptr = y_.ReadWrite();
   MFEM_VERIFY(D1D <= Q1D, "THREAD_DIRECT requires D1D <= Q1D");
   if constexpr (T_D1D > 0 && T_Q1D > 0)
   {
      if (!Device::Allows(Backend::DEVICE_MASK))
      {
         internal::pa_diff_host::HostPADiffusionApply3D<T_D1D, T_Q1D>(
            NE, symmetric, b_ptr, g_ptr, d_ptr, x_ptr, y_ptr);
         return;
      }
   }
   const auto b = Reshape(b_ptr, Q1D, D1D);
   const auto g = Reshape(g_ptr, Q1D, D1D);
   const auto d = Reshape(d_ptr, Q1D, Q1D, Q1D, symmetric ? 6 : 9, NE);
   const auto x = Reshape(x_ptr, D1D, D1D, D1D, NE);
   auto y = Reshape(y_ptr, D1D, D1D, D1D, NE);

   mfem::forall_3D<T_Q1D*T_Q1D*T_Q1D>(NE,
                                      Q1D, Q1D, Q1D,
                                      [=] MFEM_HOST_DEVICE (int e)
   {
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      constexpr int MDQ = (MQ1 > MD1) ? MQ1 : MD1;
      MFEM_SHARED real_t sBG[2][MQ1*MD1];
      real_t (*B)[MD1] = (real_t (*)[MD1]) (sBG+0);
      real_t (*G)[MD1] = (real_t (*)[MD1]) (sBG+1);
      real_t (*Bt)[MQ1] = (real_t (*)[MQ1]) (sBG+0);
      real_t (*Gt)[MQ1] = (real_t (*)[MQ1]) (sBG+1);
      MFEM_SHARED real_t sm0[3][MDQ*MDQ*MDQ];
      MFEM_SHARED real_t sm1[3][MDQ*MDQ*MDQ];
      real_t (*X)[MD1][MD1]    = (real_t (*)[MD1][MD1]) (sm0+2);
      real_t (*DDQ0)[MD1][MQ1] = (real_t (*)[MD1][MQ1]) (sm0+0);
      real_t (*DDQ1)[MD1][MQ1] = (real_t (*)[MD1][MQ1]) (sm0+1);
      real_t (*DQQ0)[MQ1][MQ1] = (real_t (*)[MQ1][MQ1]) (sm1+0);
      real_t (*DQQ1)[MQ1][MQ1] = (real_t (*)[MQ1][MQ1]) (sm1+1);
      real_t (*DQQ2)[MQ1][MQ1] = (real_t (*)[MQ1][MQ1]) (sm1+2);
      real_t (*QQQ0)[MQ1][MQ1] = (real_t (*)[MQ1][MQ1]) (sm0+0);
      real_t (*QQQ1)[MQ1][MQ1] = (real_t (*)[MQ1][MQ1]) (sm0+1);
      real_t (*QQQ2)[MQ1][MQ1] = (real_t (*)[MQ1][MQ1]) (sm0+2);
      real_t (*QQD0)[MQ1][MD1] = (real_t (*)[MQ1][MD1]) (sm1+0);
      real_t (*QQD1)[MQ1][MD1] = (real_t (*)[MQ1][MD1]) (sm1+1);
      real_t (*QQD2)[MQ1][MD1] = (real_t (*)[MQ1][MD1]) (sm1+2);
      real_t (*QDD0)[MD1][MD1] = (real_t (*)[MD1][MD1]) (sm0+0);
      real_t (*QDD1)[MD1][MD1] = (real_t (*)[MD1][MD1]) (sm0+1);
      real_t (*QDD2)[MD1][MD1] = (real_t (*)[MD1][MD1]) (sm0+2);
      MFEM_FOREACH_THREAD_DIRECT(dz,z,D1D)
      {
         MFEM_FOREACH_THREAD_DIRECT(dy,y,D1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(dx,x,D1D)
            {
               X[dz][dy][dx] = x(dx,dy,dz,e);
            }
         }
      }
      if (MFEM_THREAD_ID(z) == 0)
      {
         MFEM_FOREACH_THREAD_DIRECT(dy,y,D1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(qx,x,Q1D)
            {
               B[qx][dy] = b(qx,dy);
               G[qx][dy] = g(qx,dy);
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD_DIRECT(dz,z,D1D)
      {
         MFEM_FOREACH_THREAD_DIRECT(dy,y,D1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(qx,x,Q1D)
            {
               real_t u = 0.0, v = 0.0;
               MFEM_UNROLL(MD1)
               for (int dx = 0; dx < D1D; ++dx)
               {
                  const real_t coords = X[dz][dy][dx];
                  u += coords * B[qx][dx];
                  v += coords * G[qx][dx];
               }
               DDQ0[dz][dy][qx] = u;
               DDQ1[dz][dy][qx] = v;
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD_DIRECT(dz,z,D1D)
      {
         MFEM_FOREACH_THREAD_DIRECT(qy,y,Q1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(qx,x,Q1D)
            {
               real_t u = 0.0, v = 0.0, w = 0.0;
               MFEM_UNROLL(MD1)
               for (int dy = 0; dy < D1D; ++dy)
               {
                  u += DDQ1[dz][dy][qx] * B[qy][dy];
                  v += DDQ0[dz][dy][qx] * G[qy][dy];
                  w += DDQ0[dz][dy][qx] * B[qy][dy];
               }
               DQQ0[dz][qy][qx] = u;
               DQQ1[dz][qy][qx] = v;
               DQQ2[dz][qy][qx] = w;
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD_DIRECT(qz,z,Q1D)
      {
         MFEM_FOREACH_THREAD_DIRECT(qy,y,Q1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(qx,x,Q1D)
            {
               real_t u = 0.0, v = 0.0, w = 0.0;
               MFEM_UNROLL(MD1)
               for (int dz = 0; dz < D1D; ++dz)
               {
                  u += DQQ0[dz][qy][qx] * B[qz][dz];
                  v += DQQ1[dz][qy][qx] * B[qz][dz];
                  w += DQQ2[dz][qy][qx] * G[qz][dz];
               }
               const real_t O11 = d(qx,qy,qz,0,e);
               const real_t O12 = d(qx,qy,qz,1,e);
               const real_t O13 = d(qx,qy,qz,2,e);
               const real_t O21 = symmetric ? O12 : d(qx,qy,qz,3,e);
               const real_t O22 = symmetric ? d(qx,qy,qz,3,e) : d(qx,qy,qz,4,e);
               const real_t O23 = symmetric ? d(qx,qy,qz,4,e) : d(qx,qy,qz,5,e);
               const real_t O31 = symmetric ? O13 : d(qx,qy,qz,6,e);
               const real_t O32 = symmetric ? O23 : d(qx,qy,qz,7,e);
               const real_t O33 = symmetric ? d(qx,qy,qz,5,e) : d(qx,qy,qz,8,e);
               const real_t gX = u;
               const real_t gY = v;
               const real_t gZ = w;
               QQQ0[qz][qy][qx] = (O11*gX) + (O12*gY) + (O13*gZ);
               QQQ1[qz][qy][qx] = (O21*gX) + (O22*gY) + (O23*gZ);
               QQQ2[qz][qy][qx] = (O31*gX) + (O32*gY) + (O33*gZ);
            }
         }
      }
      MFEM_SYNC_THREAD;
      if (MFEM_THREAD_ID(z) == 0)
      {
         MFEM_FOREACH_THREAD_DIRECT(dy,y,D1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(qx,x,Q1D)
            {
               Bt[dy][qx] = b(qx,dy);
               Gt[dy][qx] = g(qx,dy);
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD_DIRECT(qz,z,Q1D)
      {
         MFEM_FOREACH_THREAD_DIRECT(qy,y,Q1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(dx,x,D1D)
            {
               real_t u = 0.0, v = 0.0, w = 0.0;
               MFEM_UNROLL(MQ1)
               for (int qx = 0; qx < Q1D; ++qx)
               {
                  u += QQQ0[qz][qy][qx] * Gt[dx][qx];
                  v += QQQ1[qz][qy][qx] * Bt[dx][qx];
                  w += QQQ2[qz][qy][qx] * Bt[dx][qx];
               }
               QQD0[qz][qy][dx] = u;
               QQD1[qz][qy][dx] = v;
               QQD2[qz][qy][dx] = w;
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD_DIRECT(qz,z,Q1D)
      {
         MFEM_FOREACH_THREAD_DIRECT(dy,y,D1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(dx,x,D1D)
            {
               real_t u = 0.0, v = 0.0, w = 0.0;
               MFEM_UNROLL(Q1D)
               for (int qy = 0; qy < Q1D; ++qy)
               {
                  u += QQD0[qz][qy][dx] * Bt[dy][qy];
                  v += QQD1[qz][qy][dx] * Gt[dy][qy];
                  w += QQD2[qz][qy][dx] * Bt[dy][qy];
               }
               QDD0[qz][dy][dx] = u;
               QDD1[qz][dy][dx] = v;
               QDD2[qz][dy][dx] = w;
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD_DIRECT(dz,z,D1D)
      {
         MFEM_FOREACH_THREAD_DIRECT(dy,y,D1D)
         {
            MFEM_FOREACH_THREAD_DIRECT(dx,x,D1D)
            {
               real_t u = 0.0, v = 0.0, w = 0.0;
               MFEM_UNROLL(MQ1)
               for (int qz = 0; qz < Q1D; ++qz)
               {
                  u += QDD0[qz][dy][dx] * Bt[dz][qz];
                  v += QDD1[qz][dy][dx] * Bt[dz][qz];
                  w += QDD2[qz][dy][dx] * Gt[dz][qz];
               }
               y(dx,dy,dz,e) += (u + v + w);
            }
         }
      }
   });
}

} // namespace internal

namespace
{
using ApplyKernelType = DiffusionIntegrator::ApplyKernelType;
using ApplySimplexKernelType = DiffusionIntegrator::ApplySimplexKernelType;
using DiagonalKernelType = DiffusionIntegrator::DiagonalKernelType;
}

template<int DIM, int D1D, int Q1D>
ApplyKernelType DiffusionIntegrator::ApplyPAKernels::Kernel()
{
   if constexpr (DIM == 2) { return internal::SmemPADiffusionApply2D<D1D, Q1D>; }
   else if constexpr (DIM == 3) { return internal::SmemPADiffusionApply3D<D1D, Q1D>; }
   else { MFEM_ABORT(""); }
   return nullptr;
}

inline
ApplyKernelType DiffusionIntegrator::ApplyPAKernels::Fallback(int dim, int, int)
{
   if (dim == 2) { return internal::PADiffusionApply2D; }
   else if (dim == 3) { return internal::PADiffusionApply3D; }
   else { MFEM_ABORT(""); }
}

template<int DIM, int D1D, int Q1D>
DiagonalKernelType DiffusionIntegrator::DiagonalPAKernels::Kernel()
{
   if constexpr (DIM == 2) { return internal::SmemPADiffusionDiagonal2D<D1D, Q1D>; }
   else if constexpr (DIM == 3) { return internal::SmemPADiffusionDiagonal3D<D1D, Q1D>; }
   else { MFEM_ABORT(""); }
   return nullptr;
}

inline DiagonalKernelType
DiffusionIntegrator::DiagonalPAKernels::Fallback(int dim, int, int)
{
   if (dim == 2) { return internal::PADiffusionDiagonal2D; }
   else if (dim == 3) { return internal::PADiffusionDiagonal3D; }
   else { MFEM_ABORT(""); }
   return nullptr;
}

/// \endcond DO_NOT_DOCUMENT

} // namespace mfem

#endif
