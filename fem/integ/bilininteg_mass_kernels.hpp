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

#ifndef MFEM_BILININTEG_MASS_KERNELS_HPP
#define MFEM_BILININTEG_MASS_KERNELS_HPP

#include "../../config/config.hpp"
#include "../../general/array.hpp"
#include "../../general/forall.hpp"
#include "../../linalg/dtensor.hpp"
#include "../../linalg/vector.hpp"
#include "../bilininteg.hpp"

#include "bilininteg_mass_pa_simplices.hpp"

#include <cmath>
#include <cstring>
#include <type_traits>

namespace mfem
{

/// \cond DO_NOT_DOCUMENT

namespace internal
{

// PA Mass Diagonal 1D kernel
inline void PAMassAssembleDiagonal1D(const int NE, const Array<real_t> &b,
                                     const Vector &d, Vector &y, const int D1D,
                                     const int Q1D)
{
   auto B = Reshape(b.Read(), Q1D, D1D);
   auto D = Reshape(d.Read(), Q1D, NE);
   auto Y = Reshape(y.ReadWrite(), D1D, NE);
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      for (int dx = 0; dx < D1D; ++dx)
      {
         for (int qx = 0; qx < Q1D; ++qx)
         {
            Y(dx, e) += B(qx, dx) * B(qx, dx) * D(qx, e);
         }
      }
   });
}

template <bool ACCUMULATE = true>
MFEM_HOST_DEVICE inline
void PAMassApply1D_Element(const int e,
                           const int NE,
                           const real_t *b_,
                           const real_t *bt_,
                           const real_t *d_,
                           const real_t *x_,
                           real_t *y_,
                           const int d1d = 0,
                           const int q1d = 0)
{
   const int D1D = d1d;
   const int Q1D = q1d;
   auto B = ConstDeviceMatrix(b_, Q1D, D1D);
   auto Bt = ConstDeviceMatrix(bt_, D1D, Q1D);
   auto D = ConstDeviceMatrix(d_, Q1D, NE);
   auto X = ConstDeviceMatrix(x_, D1D, NE);
   auto Y = DeviceMatrix(y_, D1D, NE);

   if (!ACCUMULATE)
   {
      for (int dx = 0; dx < D1D; ++dx)
      {
         Y(dx, e) = 0.0;
      }
   }

   real_t XQ[DofQuadLimits::MAX_Q1D];
   for (int qx = 0; qx < Q1D; ++qx)
   {
      XQ[qx] = 0.0;
   }
   for (int dx = 0; dx < D1D; ++dx)
   {
      const real_t s = X(dx,e);
      for (int qx = 0; qx < Q1D; ++qx)
      {
         XQ[qx] += B(qx,dx)*s;
      }
   }
   for (int qx = 0; qx < Q1D; ++qx)
   {
      const double q = XQ[qx]*D(qx,e);
      for (int dx = 0; dx < D1D; ++dx)
      {
         Y(dx,e) += Bt(dx,qx) * q;
      }
   }
}

// PA Mass Apply 1D kernel
inline void PAMassApply1D(const int NE, const Array<real_t> &b_,
                          const Array<real_t> &bt_, const Vector &d_,
                          const Vector &x_, Vector &y_, const int d1d = 0,
                          const int q1d = 0)
{
   MFEM_VERIFY(d1d <= DeviceDofQuadLimits::Get().MAX_D1D, "");
   MFEM_VERIFY(q1d <= DeviceDofQuadLimits::Get().MAX_Q1D, "");

   const auto B = b_.Read();
   const auto Bt = bt_.Read();
   const auto D = d_.Read();
   const auto X = x_.Read();
   auto Y = y_.ReadWrite();

   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      internal::PAMassApply1D_Element(e, NE, B, Bt, D, X, Y, d1d, q1d);
   });
}

// PA Mass Diagonal 2D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void PAMassAssembleDiagonal2D(const int NE,
                                     const Array<real_t> &b,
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
   auto D = Reshape(d.Read(), Q1D, Q1D, NE);
   auto Y = Reshape(y.ReadWrite(), D1D, D1D, NE);
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      real_t QD[MQ1][MD1];
      for (int qx = 0; qx < Q1D; ++qx)
      {
         for (int dy = 0; dy < D1D; ++dy)
         {
            QD[qx][dy] = 0.0;
            for (int qy = 0; qy < Q1D; ++qy)
            {
               QD[qx][dy] += B(qy, dy) * B(qy, dy) * D(qx, qy, e);
            }
         }
      }
      for (int dy = 0; dy < D1D; ++dy)
      {
         for (int dx = 0; dx < D1D; ++dx)
         {
            for (int qx = 0; qx < Q1D; ++qx)
            {
               Y(dx,dy,e) += B(qx, dx) * B(qx, dx) * QD[qx][dy];
            }
         }
      }
   });
}

namespace mass
{
constexpr int ipow(int x, int p) { return p == 0 ? 1 : x*ipow(x, p-1); }
constexpr int D(int D1D) { return (11 - D1D) / 2; }
constexpr int NBZ(int D1D)
{
   return ipow(2, D(D1D) >= 0 ? D(D1D) : 0);
}
constexpr int NBZ3D(int MDQ)
{
   return MDQ > 0 ? std::min<int>(
             (128 + MDQ * MDQ * MDQ - 1) / (MDQ * MDQ * MDQ), 64)
          : 1;
}
}

// Shared memory PA Mass Diagonal 2D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void SmemPAMassAssembleDiagonal2D(const int NE,
                                         const Array<real_t> &b_,
                                         const Vector &d_,
                                         Vector &y_,
                                         const int d1d = 0,
                                         const int q1d = 0)
{
   static constexpr int T_NBZ = mass::NBZ(T_D1D);
   static constexpr int NBZ = T_NBZ ? T_NBZ : 1;
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   const int max_q1d = T_Q1D ? T_Q1D : DeviceDofQuadLimits::Get().MAX_Q1D;
   const int max_d1d = T_D1D ? T_D1D : DeviceDofQuadLimits::Get().MAX_D1D;
   MFEM_VERIFY(D1D <= max_d1d, "");
   MFEM_VERIFY(Q1D <= max_q1d, "");
   auto b = Reshape(b_.Read(), Q1D, D1D);
   auto D = Reshape(d_.Read(), Q1D, Q1D, NE);
   auto Y = Reshape(y_.ReadWrite(), D1D, D1D, NE);
   mfem::forall_2D_batch(NE, Q1D, Q1D, NBZ, [=] MFEM_HOST_DEVICE (int e)
   {
      const int tidz = MFEM_THREAD_ID(z);
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      MFEM_SHARED real_t B[MQ1][MD1];
      MFEM_SHARED real_t QDZ[NBZ][MQ1][MD1];
      real_t (*QD)[MD1] = (real_t (*)[MD1])(QDZ + tidz);
      if (tidz == 0)
      {
         MFEM_FOREACH_THREAD(d,y,D1D)
         {
            MFEM_FOREACH_THREAD(q,x,Q1D)
            {
               B[q][d] = b(q,d);
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         MFEM_FOREACH_THREAD(dy,y,D1D)
         {
            QD[qx][dy] = 0.0;
            for (int qy = 0; qy < Q1D; ++qy)
            {
               QD[qx][dy] += B[qy][dy] * B[qy][dy] * D(qx, qy, e);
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
               // might need absolute values on next line
               Y(dx,dy,e) += B[qx][dx] * B[qx][dx] * QD[qx][dy];
            }
         }
      }
   });
}

// PA Mass Diagonal 3D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void PAMassAssembleDiagonal3D(const int NE,
                                     const Array<real_t> &b,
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
   auto D = Reshape(d.Read(), Q1D, Q1D, Q1D, NE);
   auto Y = Reshape(y.ReadWrite(), D1D, D1D, D1D, NE);
   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      real_t QQD[MQ1][MQ1][MD1];
      real_t QDD[MQ1][MD1][MD1];
      for (int qx = 0; qx < Q1D; ++qx)
      {
         for (int qy = 0; qy < Q1D; ++qy)
         {
            for (int dz = 0; dz < D1D; ++dz)
            {
               QQD[qx][qy][dz] = 0.0;
               for (int qz = 0; qz < Q1D; ++qz)
               {
                  QQD[qx][qy][dz] += B(qz, dz) * B(qz, dz) * D(qx, qy, qz, e);
               }
            }
         }
      }
      for (int qx = 0; qx < Q1D; ++qx)
      {
         for (int dz = 0; dz < D1D; ++dz)
         {
            for (int dy = 0; dy < D1D; ++dy)
            {
               QDD[qx][dy][dz] = 0.0;
               for (int qy = 0; qy < Q1D; ++qy)
               {
                  QDD[qx][dy][dz] += B(qy, dy) * B(qy, dy) * QQD[qx][qy][dz];
               }
            }
         }
      }
      for (int dz = 0; dz < D1D; ++dz)
      {
         for (int dy = 0; dy < D1D; ++dy)
         {
            for (int dx = 0; dx < D1D; ++dx)
            {
               real_t t = 0.0;
               for (int qx = 0; qx < Q1D; ++qx)
               {
                  t += B(qx, dx) * B(qx, dx) * QDD[qx][dy][dz];
               }
               Y(dx, dy, dz, e) += t;
            }
         }
      }
   });
}

// Shared memory PA Mass Diagonal 3D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void SmemPAMassAssembleDiagonal3D(const int NE,
                                         const Array<real_t> &b_,
                                         const Vector &d_,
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
   auto b = Reshape(b_.Read(), Q1D, D1D);
   auto D = Reshape(d_.Read(), Q1D, Q1D, Q1D, NE);
   auto Y = Reshape(y_.ReadWrite(), D1D, D1D, D1D, NE);
   mfem::forall_3D(NE, Q1D, Q1D, Q1D, [=] MFEM_HOST_DEVICE (int e)
   {
      const int tidz = MFEM_THREAD_ID(z);
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      MFEM_SHARED real_t B[MQ1][MD1];
      MFEM_SHARED real_t QQD[MQ1][MQ1][MD1];
      MFEM_SHARED real_t QDD[MQ1][MD1][MD1];
      if (tidz == 0)
      {
         MFEM_FOREACH_THREAD(d,y,D1D)
         {
            MFEM_FOREACH_THREAD(q,x,Q1D)
            {
               B[q][d] = b(q,d);
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         MFEM_FOREACH_THREAD(qy,y,Q1D)
         {
            MFEM_FOREACH_THREAD(dz,z,D1D)
            {
               QQD[qx][qy][dz] = 0.0;
               for (int qz = 0; qz < Q1D; ++qz)
               {
                  QQD[qx][qy][dz] += B[qz][dz] * B[qz][dz] * D(qx, qy, qz, e);
               }
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         MFEM_FOREACH_THREAD(dz,z,D1D)
         {
            MFEM_FOREACH_THREAD(dy,y,D1D)
            {
               QDD[qx][dy][dz] = 0.0;
               for (int qy = 0; qy < Q1D; ++qy)
               {
                  QDD[qx][dy][dz] += B[qy][dy] * B[qy][dy] * QQD[qx][qy][dz];
               }
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(dz,z,D1D)
      {
         MFEM_FOREACH_THREAD(dy,y,D1D)
         {
            MFEM_FOREACH_THREAD(dx,x,D1D)
            {
               real_t t = 0.0;
               for (int qx = 0; qx < Q1D; ++qx)
               {
                  t += B[qx][dx] * B[qx][dx] * QDD[qx][dy][dz];
               }
               Y(dx, dy, dz, e) += t;
            }
         }
      }
   });
}

#ifdef MFEM_USE_OCCA
// OCCA PA Mass Apply 2D kernel
void OccaPAMassApply2D(const int D1D,
                       const int Q1D,
                       const int NE,
                       const Array<real_t> &B,
                       const Array<real_t> &Bt,
                       const Vector &D,
                       const Vector &X,
                       Vector &Y);

// OCCA PA Mass Apply 3D kernel
void OccaPAMassApply3D(const int D1D,
                       const int Q1D,
                       const int NE,
                       const Array<real_t> &B,
                       const Array<real_t> &Bt,
                       const Vector &D,
                       const Vector &X,
                       Vector &Y);
#endif // MFEM_USE_OCCA

template <bool ACCUMULATE = true>
MFEM_HOST_DEVICE inline
void PAMassApply2D_Element(const int e,
                           const int NE,
                           const real_t *b_,
                           const real_t *bt_,
                           const real_t *d_,
                           const real_t *x_,
                           real_t *y_,
                           const int d1d = 0,
                           const int q1d = 0)
{
   const int D1D = d1d;
   const int Q1D = q1d;
   auto B = ConstDeviceMatrix(b_, Q1D, D1D);
   auto Bt = ConstDeviceMatrix(bt_, D1D, Q1D);
   auto D = ConstDeviceCube(d_, Q1D, Q1D, NE);
   auto X = ConstDeviceCube(x_, D1D, D1D, NE);
   auto Y = DeviceCube(y_, D1D, D1D, NE);

   if (!ACCUMULATE)
   {
      for (int dy = 0; dy < D1D; ++dy)
      {
         for (int dx = 0; dx < D1D; ++dx)
         {
            Y(dx, dy, e) = 0.0;
         }
      }
   }

   constexpr int max_D1D = DofQuadLimits::MAX_D1D;
   constexpr int max_Q1D = DofQuadLimits::MAX_Q1D;
   real_t sol_xy[max_Q1D][max_Q1D];
   for (int qy = 0; qy < Q1D; ++qy)
   {
      for (int qx = 0; qx < Q1D; ++qx)
      {
         sol_xy[qy][qx] = 0.0;
      }
   }
   for (int dy = 0; dy < D1D; ++dy)
   {
      real_t sol_x[max_Q1D];
      for (int qy = 0; qy < Q1D; ++qy)
      {
         sol_x[qy] = 0.0;
      }
      for (int dx = 0; dx < D1D; ++dx)
      {
         const real_t s = X(dx,dy,e);
         for (int qx = 0; qx < Q1D; ++qx)
         {
            sol_x[qx] += B(qx,dx)* s;
         }
      }
      for (int qy = 0; qy < Q1D; ++qy)
      {
         const real_t d2q = B(qy,dy);
         for (int qx = 0; qx < Q1D; ++qx)
         {
            sol_xy[qy][qx] += d2q * sol_x[qx];
         }
      }
   }
   for (int qy = 0; qy < Q1D; ++qy)
   {
      for (int qx = 0; qx < Q1D; ++qx)
      {
         sol_xy[qy][qx] *= D(qx,qy,e);
      }
   }
   for (int qy = 0; qy < Q1D; ++qy)
   {
      real_t sol_x[max_D1D];
      for (int dx = 0; dx < D1D; ++dx)
      {
         sol_x[dx] = 0.0;
      }
      for (int qx = 0; qx < Q1D; ++qx)
      {
         const real_t s = sol_xy[qy][qx];
         for (int dx = 0; dx < D1D; ++dx)
         {
            sol_x[dx] += Bt(dx,qx) * s;
         }
      }
      for (int dy = 0; dy < D1D; ++dy)
      {
         const real_t q2d = Bt(dy,qy);
         for (int dx = 0; dx < D1D; ++dx)
         {
            Y(dx,dy,e) += q2d * sol_x[dx];
         }
      }
   }
}

template<int T_D1D, int T_Q1D, int T_NBZ, bool ACCUMULATE = true>
MFEM_HOST_DEVICE inline
void SmemPAMassApply2D_Element(const int e,
                               const int NE,
                               const real_t *b_,
                               const real_t *d_,
                               const real_t *x_,
                               real_t *y_,
                               int d1d = 0,
                               int q1d = 0)
{
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   constexpr int NBZ = T_NBZ ? T_NBZ : 1;

   constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
   constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
   constexpr int MDQ = (MQ1 > MD1) ? MQ1 : MD1;

   auto b = ConstDeviceMatrix(b_, Q1D, D1D);
   auto D = ConstDeviceCube(d_, Q1D, Q1D, NE);
   auto x = ConstDeviceCube(x_, D1D, D1D, NE);
   auto Y = DeviceCube(y_, D1D, D1D, NE);

   const int tidz = MFEM_THREAD_ID(z);

   MFEM_SHARED real_t BBt[MQ1*MD1];
   real_t (*B)[MD1] = (real_t (*)[MD1]) BBt;
   real_t (*Bt)[MQ1] = (real_t (*)[MQ1]) BBt;
   MFEM_SHARED real_t sm0[NBZ][MDQ*MDQ];
   MFEM_SHARED real_t sm1[NBZ][MDQ*MDQ];
   real_t (*X)[MD1] = (real_t (*)[MD1]) (sm0 + tidz);
   real_t (*DQ)[MQ1] = (real_t (*)[MQ1]) (sm1 + tidz);
   real_t (*QQ)[MQ1] = (real_t (*)[MQ1]) (sm0 + tidz);
   real_t (*QD)[MD1] = (real_t (*)[MD1]) (sm1 + tidz);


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
         }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(dy,y,D1D)
   {
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         real_t dq = 0.0;
         for (int dx = 0; dx < D1D; ++dx)
         {
            dq += X[dy][dx] * B[qx][dx];
         }
         DQ[dy][qx] = dq;
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(qy,y,Q1D)
   {
      MFEM_FOREACH_THREAD(qx,x,Q1D)
      {
         real_t qq = 0.0;
         for (int dy = 0; dy < D1D; ++dy)
         {
            qq += DQ[dy][qx] * B[qy][dy];
         }
         QQ[qy][qx] = qq * D(qx, qy, e);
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
         }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(qy,y,Q1D)
   {
      MFEM_FOREACH_THREAD(dx,x,D1D)
      {
         real_t dq = 0.0;
         for (int qx = 0; qx < Q1D; ++qx)
         {
            dq += QQ[qy][qx] * Bt[dx][qx];
         }
         QD[qy][dx] = dq;
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(dy,y,D1D)
   {
      MFEM_FOREACH_THREAD(dx,x,D1D)
      {
         real_t dd = 0.0;
         for (int qy = 0; qy < Q1D; ++qy)
         {
            dd += (QD[qy][dx] * Bt[dy][qy]);
         }
         if (ACCUMULATE)
         {
            Y(dx, dy, e) += dd;
         }
         else
         {
            Y(dx, dy, e) = dd;
         }
      }
   }
}

template <bool ACCUMULATE = true>
MFEM_HOST_DEVICE inline
void PAMassApply3D_Element(const int e,
                           const int NE,
                           const real_t *b_,
                           const real_t *bt_,
                           const real_t *d_,
                           const real_t *x_,
                           real_t *y_,
                           const int d1d,
                           const int q1d)
{
   const int D1D = d1d;
   const int Q1D = q1d;
   auto B = ConstDeviceMatrix(b_, Q1D, D1D);
   auto Bt = ConstDeviceMatrix(bt_, D1D, Q1D);
   auto D = DeviceTensor<4,const real_t>(d_, Q1D, Q1D, Q1D, NE);
   auto X = DeviceTensor<4,const real_t>(x_, D1D, D1D, D1D, NE);
   auto Y = DeviceTensor<4,real_t>(y_, D1D, D1D, D1D, NE);

   if (!ACCUMULATE)
   {
      for (int dz = 0; dz < D1D; ++dz)
      {
         for (int dy = 0; dy < D1D; ++dy)
         {
            for (int dx = 0; dx < D1D; ++dx)
            {
               Y(dx, dy, dz, e) = 0.0;
            }
         }
      }
   }

   constexpr int max_D1D = DofQuadLimits::MAX_D1D;
   constexpr int max_Q1D = DofQuadLimits::MAX_Q1D;
   real_t sol_xyz[max_Q1D][max_Q1D][max_Q1D];
   for (int qz = 0; qz < Q1D; ++qz)
   {
      for (int qy = 0; qy < Q1D; ++qy)
      {
         for (int qx = 0; qx < Q1D; ++qx)
         {
            sol_xyz[qz][qy][qx] = 0.0;
         }
      }
   }
   for (int dz = 0; dz < D1D; ++dz)
   {
      real_t sol_xy[max_Q1D][max_Q1D];
      for (int qy = 0; qy < Q1D; ++qy)
      {
         for (int qx = 0; qx < Q1D; ++qx)
         {
            sol_xy[qy][qx] = 0.0;
         }
      }
      for (int dy = 0; dy < D1D; ++dy)
      {
         real_t sol_x[max_Q1D];
         for (int qx = 0; qx < Q1D; ++qx)
         {
            sol_x[qx] = 0;
         }
         for (int dx = 0; dx < D1D; ++dx)
         {
            const real_t s = X(dx,dy,dz,e);
            for (int qx = 0; qx < Q1D; ++qx)
            {
               sol_x[qx] += B(qx,dx) * s;
            }
         }
         for (int qy = 0; qy < Q1D; ++qy)
         {
            const real_t wy = B(qy,dy);
            for (int qx = 0; qx < Q1D; ++qx)
            {
               sol_xy[qy][qx] += wy * sol_x[qx];
            }
         }
      }
      for (int qz = 0; qz < Q1D; ++qz)
      {
         const real_t wz = B(qz,dz);
         for (int qy = 0; qy < Q1D; ++qy)
         {
            for (int qx = 0; qx < Q1D; ++qx)
            {
               sol_xyz[qz][qy][qx] += wz * sol_xy[qy][qx];
            }
         }
      }
   }
   for (int qz = 0; qz < Q1D; ++qz)
   {
      for (int qy = 0; qy < Q1D; ++qy)
      {
         for (int qx = 0; qx < Q1D; ++qx)
         {
            sol_xyz[qz][qy][qx] *= D(qx,qy,qz,e);
         }
      }
   }
   for (int qz = 0; qz < Q1D; ++qz)
   {
      real_t sol_xy[max_D1D][max_D1D];
      for (int dy = 0; dy < D1D; ++dy)
      {
         for (int dx = 0; dx < D1D; ++dx)
         {
            sol_xy[dy][dx] = 0;
         }
      }
      for (int qy = 0; qy < Q1D; ++qy)
      {
         real_t sol_x[max_D1D];
         for (int dx = 0; dx < D1D; ++dx)
         {
            sol_x[dx] = 0;
         }
         for (int qx = 0; qx < Q1D; ++qx)
         {
            const real_t s = sol_xyz[qz][qy][qx];
            for (int dx = 0; dx < D1D; ++dx)
            {
               sol_x[dx] += Bt(dx,qx) * s;
            }
         }
         for (int dy = 0; dy < D1D; ++dy)
         {
            const real_t wy = Bt(dy,qy);
            for (int dx = 0; dx < D1D; ++dx)
            {
               sol_xy[dy][dx] += wy * sol_x[dx];
            }
         }
      }
      for (int dz = 0; dz < D1D; ++dz)
      {
         const real_t wz = Bt(dz,qz);
         for (int dy = 0; dy < D1D; ++dy)
         {
            for (int dx = 0; dx < D1D; ++dx)
            {
               Y(dx,dy,dz,e) += wz * sol_xy[dy][dx];
            }
         }
      }
   }
}

template <int T_D1D, int T_Q1D, int TBATCH, bool ACCUMULATE = true>
MFEM_HOST_DEVICE inline void
SmemPAMassApply3D_Element(const int e, const int NE, const real_t *b_,
                          const real_t *d_, const real_t *x_, real_t *y_,
                          int d1d = 0, int q1d = 0)
{
   static_assert(TBATCH > 0, "TBATCH must be positive");
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
   constexpr int tbatch = TBATCH;
   const int tidz = MFEM_THREAD_ID(z);
#else
   // host always batch size 1
   constexpr int tbatch = 1;
   constexpr int tidz = 0;
#endif
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
   constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
   constexpr int MDQ = (MQ1 > MD1) ? MQ1 : MD1;

   auto b = ConstDeviceMatrix(b_, Q1D, D1D);
   auto d = DeviceTensor<4,const real_t>(d_, Q1D, Q1D, Q1D, NE);
   auto x = DeviceTensor<4,const real_t>(x_, D1D, D1D, D1D, NE);
   auto y = DeviceTensor<4,real_t>(y_, D1D, D1D, D1D, NE);

   MFEM_SHARED real_t sDQ[MQ1*MD1];
   real_t (*B)[MD1] = (real_t (*)[MD1]) sDQ;
   real_t (*Bt)[MQ1] = (real_t (*)[MQ1]) sDQ;
   MFEM_SHARED real_t sm0[tbatch][MDQ*MDQ*MDQ];
   MFEM_SHARED real_t sm1[tbatch][MDQ*MDQ*MDQ];
   real_t (*X)[MD1][MD1]   = (real_t (*)[MD1][MD1]) (sm0+tidz);
   real_t (*DDQ)[MD1][MQ1] = (real_t (*)[MD1][MQ1]) (sm1+tidz);
   real_t (*DQQ)[MQ1][MQ1] = (real_t (*)[MQ1][MQ1]) (sm0+tidz);
   real_t (*QQQ)[MQ1][MQ1] = (real_t (*)[MQ1][MQ1]) (sm1+tidz);
   real_t (*QQD)[MQ1][MD1] = (real_t (*)[MQ1][MD1]) (sm0+tidz);
   real_t (*QDD)[MD1][MD1] = (real_t (*)[MD1][MD1]) (sm1+tidz);
   MFEM_FOREACH_THREAD(dy, y, D1D)
   {
      MFEM_FOREACH_THREAD(dx, x, D1D)
      {
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; ++dz)
         {
            X[dz][dy][dx] = x(dx, dy, dz, e);
         }
      }
      MFEM_FOREACH_THREAD(dx, x, Q1D) { B[dx][dy] = b(dx, dy); }
   }
   if (tidz == 0)
   {
      MFEM_FOREACH_THREAD(dy, y, D1D)
      {
         MFEM_FOREACH_THREAD(dx, x, Q1D) { B[dx][dy] = b(dx, dy); }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(dy, y, D1D)
   {
      MFEM_FOREACH_THREAD(qx, x, Q1D)
      {
         real_t u[D1D];
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; dz++)
         {
            u[dz] = 0;
         }
         MFEM_UNROLL(MD1)
         for (int dx = 0; dx < D1D; ++dx)
         {
            MFEM_UNROLL(MD1)
            for (int dz = 0; dz < D1D; ++dz)
            {
               u[dz] += X[dz][dy][dx] * B[qx][dx];
            }
         }
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; ++dz)
         {
            DDQ[dz][dy][qx] = u[dz];
         }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(qy, y, Q1D)
   {
      MFEM_FOREACH_THREAD(qx, x, Q1D)
      {
         real_t u[D1D];
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; dz++)
         {
            u[dz] = 0;
         }
         MFEM_UNROLL(MD1)
         for (int dy = 0; dy < D1D; ++dy)
         {
            MFEM_UNROLL(MD1)
            for (int dz = 0; dz < D1D; dz++)
            {
               u[dz] += DDQ[dz][dy][qx] * B[qy][dy];
            }
         }
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; dz++)
         {
            DQQ[dz][qy][qx] = u[dz];
         }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(qy, y, Q1D)
   {
      MFEM_FOREACH_THREAD(qx, x, Q1D)
      {
         real_t u[Q1D];
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; qz++)
         {
            u[qz] = 0;
         }
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; ++dz)
         {
            MFEM_UNROLL(MQ1)
            for (int qz = 0; qz < Q1D; qz++)
            {
               u[qz] += DQQ[dz][qy][qx] * B[qz][dz];
            }
         }
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; qz++)
         {
            QQQ[qz][qy][qx] = u[qz] * d(qx, qy, qz, e);
         }
      }
   }
   MFEM_SYNC_THREAD;
   if (tidz == 0)
   {
      MFEM_FOREACH_THREAD(di, y, D1D)
      {
         MFEM_FOREACH_THREAD(q, x, Q1D) { Bt[di][q] = b(q, di); }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(qy, y, Q1D)
   {
      MFEM_FOREACH_THREAD(dx, x, D1D)
      {
         real_t u[Q1D];
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; ++qz)
         {
            u[qz] = 0;
         }
         MFEM_UNROLL(MQ1)
         for (int qx = 0; qx < Q1D; ++qx)
         {
            MFEM_UNROLL(MQ1)
            for (int qz = 0; qz < Q1D; ++qz)
            {
               u[qz] += QQQ[qz][qy][qx] * Bt[dx][qx];
            }
         }
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; ++qz)
         {
            QQD[qz][qy][dx] = u[qz];
         }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(dy, y, D1D)
   {
      MFEM_FOREACH_THREAD(dx, x, D1D)
      {
         real_t u[Q1D];
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; ++qz)
         {
            u[qz] = 0;
         }
         MFEM_UNROLL(MQ1)
         for (int qy = 0; qy < Q1D; ++qy)
         {
            MFEM_UNROLL(MQ1)
            for (int qz = 0; qz < Q1D; ++qz)
            {
               u[qz] += QQD[qz][qy][dx] * Bt[dy][qy];
            }
         }
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; ++qz)
         {
            QDD[qz][dy][dx] = u[qz];
         }
      }
   }
   MFEM_SYNC_THREAD;
   MFEM_FOREACH_THREAD(dy, y, D1D)
   {
      MFEM_FOREACH_THREAD(dx, x, D1D)
      {
         real_t u[D1D];
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; ++dz)
         {
            u[dz] = 0;
         }
         MFEM_UNROLL(MQ1)
         for (int qz = 0; qz < Q1D; ++qz)
         {
            MFEM_UNROLL(MD1)
            for (int dz = 0; dz < D1D; ++dz)
            {
               u[dz] += QDD[qz][dy][dx] * Bt[dz][qz];
            }
         }
         MFEM_UNROLL(MD1)
         for (int dz = 0; dz < D1D; ++dz)
         {
            if (ACCUMULATE)
            {
               y(dx, dy, dz, e) += u[dz];
            }
            else
            {
               y(dx, dy, dz, e) = u[dz];
            }
         }
      }
   }
   MFEM_SYNC_THREAD;
}

// PA Mass Apply 2D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void PAMassApply2D(const int NE,
                          const Array<real_t> &b_,
                          const Array<real_t> &bt_,
                          const Vector &d_,
                          const Vector &x_,
                          Vector &y_,
                          const int d1d = 0,
                          const int q1d = 0)
{
   MFEM_VERIFY(T_D1D ? T_D1D : d1d <= DeviceDofQuadLimits::Get().MAX_D1D, "");
   MFEM_VERIFY(T_Q1D ? T_Q1D : q1d <= DeviceDofQuadLimits::Get().MAX_Q1D, "");

   const auto B = b_.Read();
   const auto Bt = bt_.Read();
   const auto D = d_.Read();
   const auto X = x_.Read();
   auto Y = y_.ReadWrite();

   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      internal::PAMassApply2D_Element(e, NE, B, Bt, D, X, Y, d1d, q1d);
   });
}

// Shared memory PA Mass Apply 2D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void SmemPAMassApply2D(const int NE,
                              const Array<real_t> &b_,
                              const Array<real_t> &bt_,
                              const Vector &d_,
                              const Vector &x_,
                              Vector &y_,
                              const int d1d = 0,
                              const int q1d = 0)
{
   MFEM_CONTRACT_VAR(bt_);
   static constexpr int T_NBZ = mass::NBZ(T_D1D);
   static constexpr int NBZ = T_NBZ ? T_NBZ : 1;
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   const int max_q1d = T_Q1D ? T_Q1D : DeviceDofQuadLimits::Get().MAX_Q1D;
   const int max_d1d = T_D1D ? T_D1D : DeviceDofQuadLimits::Get().MAX_D1D;
   MFEM_VERIFY(D1D <= max_d1d, "");
   MFEM_VERIFY(Q1D <= max_q1d, "");
   const auto b = b_.Read();
   const auto D = d_.Read();
   const auto x = x_.Read();
   auto Y = y_.ReadWrite();
   mfem::forall_2D_batch(NE, Q1D, Q1D, NBZ, [=] MFEM_HOST_DEVICE (int e)
   {
      internal::SmemPAMassApply2D_Element<T_D1D,T_Q1D,T_NBZ>(
         e, NE, b, D, x, Y, d1d, q1d);
   });
}

// PA Mass Apply 3D kernel
template<int T_D1D = 0, int T_Q1D = 0>
inline void PAMassApply3D(const int NE,
                          const Array<real_t> &b_,
                          const Array<real_t> &bt_,
                          const Vector &d_,
                          const Vector &x_,
                          Vector &y_,
                          const int d1d = 0,
                          const int q1d = 0)
{
   MFEM_VERIFY(T_D1D ? T_D1D : d1d <= DeviceDofQuadLimits::Get().MAX_D1D, "");
   MFEM_VERIFY(T_Q1D ? T_Q1D : q1d <= DeviceDofQuadLimits::Get().MAX_Q1D, "");

   const auto B = b_.Read();
   const auto Bt = bt_.Read();
   const auto D = d_.Read();
   const auto X = x_.Read();
   auto Y = y_.ReadWrite();

   mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
   {
      internal::PAMassApply3D_Element(e, NE, B, Bt, D, X, Y, d1d, q1d);
   });
}

namespace pa_mass_host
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

template <int IN, int OUT>
struct HalfBasisSym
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
inline HalfBasisSym<IN, OUT> BuildHalfBasisSym(Fn &&entry)
{
   HalfBasisSym<IN, OUT> hb{};
   constexpr int H_IN = HalfBasisSym<IN, OUT>::H_IN;
   constexpr int H_OUT = HalfBasisSym<IN, OUT>::H_OUT;
   constexpr bool IN_ODD = HalfBasisSym<IN, OUT>::IN_ODD;
   constexpr bool OUT_ODD = HalfBasisSym<IN, OUT>::OUT_ODD;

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

template <int IN, int OUT, int V, bool ADD = false>
inline void ContractVecSymEO(const HalfBasisSym<IN, OUT> &hb,
                             const real_t *in,
                             real_t *out)
{
   constexpr int H_IN = HalfBasisSym<IN, OUT>::H_IN;
   constexpr int H_OUT = HalfBasisSym<IN, OUT>::H_OUT;
   constexpr bool IN_ODD = HalfBasisSym<IN, OUT>::IN_ODD;
   constexpr bool OUT_ODD = HalfBasisSym<IN, OUT>::OUT_ODD;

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
            const real_t r1 = ye[v] - yo[v];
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
      if constexpr (IN_ODD)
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
               yc[v] += wm * xe[k][v];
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

template <int T_D1D, int T_Q1D, bool ACCUMULATE>
inline void ApplyElemMassEO(const int e,
                            const HalfBasisSym<T_D1D, T_Q1D> &bf,
                            const HalfBasisSym<T_Q1D, T_D1D> &bt,
                            const real_t *d_,
                            const real_t *x_,
                            real_t *y_)
{
   constexpr int DD = T_D1D * T_D1D;
   constexpr int QQ = T_Q1D * T_Q1D;
   constexpr int DDD = DD * T_D1D;
   constexpr int QQQ = QQ * T_Q1D;

   const real_t *xe = x_ + static_cast<size_t>(e) * DDD;
   const real_t *de = d_ + static_cast<size_t>(e) * QQQ;
   real_t *ye = y_ + static_cast<size_t>(e) * DDD;

   // Stage 1: Z-fwd (dz->qz) over V = D1D*D1D contiguous stride-1
   real_t buf[T_Q1D][DD];
   ContractVecSymEO<T_D1D, T_Q1D, DD, false>(bf, xe, &buf[0][0]);

   // Stages 2-5: per qz slice (Y-fwd -> tr -> X-fwd -> D -> X-bwd -> tr -> Y-bwd)
   for (int qz = 0; qz < T_Q1D; ++qz)
   {
      real_t sy[T_Q1D][T_D1D];
      ContractVecSymEO<T_D1D, T_Q1D, T_D1D, false>(bf, buf[qz], &sy[0][0]);

      real_t t1[T_D1D][T_Q1D];
      for (int dx = 0; dx < T_D1D; ++dx)
      {
         for (int qy = 0; qy < T_Q1D; ++qy)
         {
            t1[dx][qy] = sy[qy][dx];
         }
      }

      real_t sx[T_Q1D][T_Q1D];
      ContractVecSymEO<T_D1D, T_Q1D, T_Q1D, false>(bf, &t1[0][0], &sx[0][0]);

      const real_t *dz = de + qz * QQ;
      for (int qx = 0; qx < T_Q1D; ++qx)
      {
         for (int qy = 0; qy < T_Q1D; ++qy)
         {
            sx[qx][qy] *= dz[qx + T_Q1D * qy];
         }
      }

      real_t t2[T_D1D][T_Q1D];
      ContractVecSymEO<T_Q1D, T_D1D, T_Q1D, false>(bt, &sx[0][0], &t2[0][0]);

      real_t s3[T_Q1D][T_D1D];
      for (int qy = 0; qy < T_Q1D; ++qy)
      {
         for (int dx = 0; dx < T_D1D; ++dx)
         {
            s3[qy][dx] = t2[dx][qy];
         }
      }

      ContractVecSymEO<T_Q1D, T_D1D, T_D1D, false>(bt, &s3[0][0], buf[qz]);
   }

   // Stage 6: Z-bwd (qz->dz) over V = D1D*D1D contiguous, directly into ye
   ContractVecSymEO<T_Q1D, T_D1D, DD, ACCUMULATE>(bt, &buf[0][0], ye);
}

template <int T_D1D, int T_Q1D, bool ACCUMULATE>
inline void ApplyElemMassGen(const int e,
                             const real_t (&B)[T_Q1D][T_D1D],
                             const real_t (&Bt)[T_D1D][T_Q1D],
                             const real_t *d_,
                             const real_t *x_,
                             real_t *y_)
{
   constexpr int DD = T_D1D * T_D1D;
   constexpr int QQ = T_Q1D * T_Q1D;
   constexpr int DDD = DD * T_D1D;
   constexpr int QQQ = QQ * T_Q1D;

   const real_t *xe = x_ + static_cast<size_t>(e) * DDD;
   const real_t *de = d_ + static_cast<size_t>(e) * QQQ;
   real_t *ye = y_ + static_cast<size_t>(e) * DDD;

   real_t buf[T_Q1D][DD];
   ContractVecGen<T_D1D, T_Q1D, DD, false>(B, xe, &buf[0][0]);

   for (int qz = 0; qz < T_Q1D; ++qz)
   {
      real_t sy[T_Q1D][T_D1D];
      ContractVecGen<T_D1D, T_Q1D, T_D1D, false>(B, buf[qz], &sy[0][0]);

      real_t t1[T_D1D][T_Q1D];
      for (int dx = 0; dx < T_D1D; ++dx)
      {
         for (int qy = 0; qy < T_Q1D; ++qy)
         {
            t1[dx][qy] = sy[qy][dx];
         }
      }

      real_t sx[T_Q1D][T_Q1D];
      ContractVecGen<T_D1D, T_Q1D, T_Q1D, false>(B, &t1[0][0], &sx[0][0]);

      const real_t *dz = de + qz * QQ;
      for (int qx = 0; qx < T_Q1D; ++qx)
      {
         for (int qy = 0; qy < T_Q1D; ++qy)
         {
            sx[qx][qy] *= dz[qx + T_Q1D * qy];
         }
      }

      real_t t2[T_D1D][T_Q1D];
      ContractVecGen<T_Q1D, T_D1D, T_Q1D, false>(Bt, &sx[0][0], &t2[0][0]);

      real_t s3[T_Q1D][T_D1D];
      for (int qy = 0; qy < T_Q1D; ++qy)
      {
         for (int dx = 0; dx < T_D1D; ++dx)
         {
            s3[qy][dx] = t2[dx][qy];
         }
      }

      ContractVecGen<T_Q1D, T_D1D, T_D1D, false>(Bt, &s3[0][0], buf[qz]);
   }

   ContractVecGen<T_Q1D, T_D1D, DD, ACCUMULATE>(Bt, &buf[0][0], ye);
}

template <int T_D1D, int T_Q1D, bool ACCUMULATE = true>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline void HostPAMassApply3D_EO(const int NE,
                                 const HalfBasisSym<T_D1D, T_Q1D> &bf,
                                 const HalfBasisSym<T_Q1D, T_D1D> &bt,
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
      auto store4 = [](real_t *p, v4r v)
      {
         if constexpr (ACCUMULATE)
         {
            v4r cur;
            std::memcpy(&cur, p, sizeof(cur));
            cur = cur + v;
            std::memcpy(p, &cur, sizeof(cur));
         }
         else
         {
            std::memcpy(p, &v, sizeof(v));
         }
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
      const EO4V vf =
      {
         splat4(bf.be[0][0]), splat4(bf.be[0][1]),
         splat4(bf.be[1][0]), splat4(bf.be[1][1]),
         splat4(bf.bo[0][0]), splat4(bf.bo[0][1]),
         splat4(bf.bo[1][0]), splat4(bf.bo[1][1])
      };
      const EO4V vt =
      {
         splat4(bt.be[0][0]), splat4(bt.be[0][1]),
         splat4(bt.be[1][0]), splat4(bt.be[1][1]),
         splat4(bt.bo[0][0]), splat4(bt.bo[0][1]),
         splat4(bt.bo[1][0]), splat4(bt.bo[1][1])
      };
      auto eo4 = [](const EO4V &m, v4r x0, v4r x1, v4r x2, v4r x3,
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
      auto run_elem = [&](int e)
      {
         const real_t *xe = x_ + static_cast<size_t>(e) * 64;
         const real_t *de = d_ + static_cast<size_t>(e) * 64;
         real_t *ye = y_ + static_cast<size_t>(e) * 64;
         v4r buf[16];
         for (int dz = 0; dz < 4; ++dz)
         {
            const real_t *xz = xe + dz * 16;
            v4r c0, c1, c2, c3, s0, s1, s2, s3, r0, r1, r2, r3;
            tr4(load4(xz), load4(xz + 4), load4(xz + 8), load4(xz + 12),
                c0, c1, c2, c3);
            eo4(vf, c0, c1, c2, c3, s0, s1, s2, s3);
            tr4(s0, s1, s2, s3, r0, r1, r2, r3);
            eo4(vf, r0, r1, r2, r3,
                buf[dz * 4], buf[dz * 4 + 1], buf[dz * 4 + 2], buf[dz * 4 + 3]);
         }
         for (int qy = 0; qy < 4; ++qy)
         {
            v4r f0, f1, f2, f3;
            eo4(vf, buf[qy], buf[4 + qy], buf[8 + qy], buf[12 + qy],
                f0, f1, f2, f3);
            const int q4 = qy * 4;
            f0 = f0 * load4(de + q4);
            f1 = f1 * load4(de + 16 + q4);
            f2 = f2 * load4(de + 32 + q4);
            f3 = f3 * load4(de + 48 + q4);
            eo4(vt, f0, f1, f2, f3,
                buf[qy], buf[4 + qy], buf[8 + qy], buf[12 + qy]);
         }
         for (int dz = 0; dz < 4; ++dz)
         {
            v4r y0, y1, y2, y3, c0, c1, c2, c3, o0, o1, o2, o3, r0, r1, r2, r3;
            eo4(vt, buf[dz * 4], buf[dz * 4 + 1],
                buf[dz * 4 + 2], buf[dz * 4 + 3], y0, y1, y2, y3);
            tr4(y0, y1, y2, y3, c0, c1, c2, c3);
            eo4(vt, c0, c1, c2, c3, o0, o1, o2, o3);
            tr4(o0, o1, o2, o3, r0, r1, r2, r3);
            real_t *yz = ye + dz * 16;
            store4(yz, r0);
            store4(yz + 4, r1);
            store4(yz + 8, r2);
            store4(yz + 12, r3);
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
                    [=, &bf, &bt](int e)
      {
         ApplyElemMassEO<T_D1D, T_Q1D, ACCUMULATE>(e, bf, bt, d_, x_, y_);
      });
      return;
   }
#endif
   for (int e = 0; e < NE; ++e)
   {
      ApplyElemMassEO<T_D1D, T_Q1D, ACCUMULATE>(e, bf, bt, d_, x_, y_);
   }
}

template <int T_D1D, int T_Q1D, bool ACCUMULATE = true>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline void HostPAMassApply3D_Gen(const int NE,
                                  const real_t (&B)[T_Q1D][T_D1D],
                                  const real_t (&Bt)[T_D1D][T_Q1D],
                                  const real_t *d_,
                                  const real_t *x_,
                                  real_t *y_)
{
#if defined(MFEM_USE_OPENMP) || defined(MFEM_USE_RAJA)
   if (Device::Allows(Backend::OMP_MASK | Backend::RAJA_CPU))
   {
      ForallWrap<1>(true, NE, [=] MFEM_HOST_DEVICE (int) {},
                    [=, &B, &Bt](int e)
      {
         ApplyElemMassGen<T_D1D, T_Q1D, ACCUMULATE>(e, B, Bt, d_, x_, y_);
      });
      return;
   }
#endif
   for (int e = 0; e < NE; ++e)
   {
      ApplyElemMassGen<T_D1D, T_Q1D, ACCUMULATE>(e, B, Bt, d_, x_, y_);
   }
}

template <int T_D1D, int T_Q1D, bool ACCUMULATE = true>
inline void HostPAMassApply3D(const int NE,
                              const real_t *b_,
                              const real_t *d_,
                              const real_t *x_,
                              real_t *y_)
{
   if (NE <= 0) { return; }
   if (IsCentrosymmetric<T_D1D, T_Q1D>(b_))
   {
      const auto bf = BuildHalfBasisSym<T_D1D, T_Q1D>(
                         [b_](int q, int d) { return b_[q + T_Q1D * d]; });
      const auto bt = BuildHalfBasisSym<T_Q1D, T_D1D>(
                         [b_](int d, int q) { return b_[q + T_Q1D * d]; });
      HostPAMassApply3D_EO<T_D1D, T_Q1D, ACCUMULATE>(NE, bf, bt, d_, x_, y_);
   }
   else
   {
      real_t B[T_Q1D][T_D1D];
      real_t Bt[T_D1D][T_Q1D];
      for (int d = 0; d < T_D1D; ++d)
      {
         for (int q = 0; q < T_Q1D; ++q)
         {
            const real_t v = b_[q + T_Q1D * d];
            B[q][d] = v;
            Bt[d][q] = v;
         }
      }
      HostPAMassApply3D_Gen<T_D1D, T_Q1D, ACCUMULATE>(NE, B, Bt, d_, x_, y_);
   }
}

} // namespace pa_mass_host

// Shared memory PA Mass Apply 3D kernel
template<int T_D1D = 0, int T_Q1D = 0, int TBATCH=1>
inline void SmemPAMassApply3D(const int NE,
                              const Array<real_t> &b_,
                              const Array<real_t> &bt_,
                              const Vector &d_,
                              const Vector &x_,
                              Vector &y_,
                              const int d1d = 0,
                              const int q1d = 0)
{
   static_assert(T_D1D > 0, "T_D1D must be positive");
   static_assert(T_Q1D > 0, "T_Q1D must be positive");
   static_assert(TBATCH > 0, "TBATCH must be positive");
   MFEM_CONTRACT_VAR(bt_);
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   const int max_q1d = T_Q1D ? T_Q1D : DeviceDofQuadLimits::Get().MAX_Q1D;
   const int max_d1d = T_D1D ? T_D1D : DeviceDofQuadLimits::Get().MAX_D1D;
   MFEM_VERIFY(D1D <= max_d1d, "");
   MFEM_VERIFY(Q1D <= max_q1d, "");
   const auto b = b_.Read();
   const auto d = d_.Read();
   const auto x = x_.Read();
   auto y = y_.ReadWrite();
   if (!Device::Allows(Backend::DEVICE_MASK))
   {
      internal::pa_mass_host::HostPAMassApply3D<T_D1D, T_Q1D, true>(
         NE, b, d, x, y);
      return;
   }
   mfem::forall_2D_batch<T_Q1D * T_Q1D * TBATCH>(NE, Q1D, Q1D, TBATCH,
                                                 [=] MFEM_HOST_DEVICE(int e)
   {
      internal::SmemPAMassApply3D_Element<T_D1D, T_Q1D, TBATCH>(e, NE, b, d, x,
                                                                y, d1d, q1d);
   });
}

template<int T_D1D = 0, int T_Q1D = 0>
inline void EAMassAssemble1D(const int NE,
                             const Array<real_t> &basis,
                             const Vector &padata,
                             Vector &eadata,
                             const bool add,
                             const int d1d = 0,
                             const int q1d = 0)
{
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   MFEM_VERIFY(D1D <= DeviceDofQuadLimits::Get().MAX_D1D, "");
   MFEM_VERIFY(Q1D <= DeviceDofQuadLimits::Get().MAX_Q1D, "");
   const auto B = Reshape(basis.Read(), Q1D, D1D);
   const auto D = Reshape(padata.Read(), Q1D, NE);
   auto M = Reshape(add ? eadata.ReadWrite() : eadata.Write(), D1D, D1D, NE);
   mfem::forall_2D(NE, D1D, D1D, [=] MFEM_HOST_DEVICE (int e)
   {
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      MFEM_FOREACH_THREAD(i1,x,D1D)
      {
         real_t r_Bi[MQ1];
         for (int q = 0; q < Q1D; q++) { r_Bi[q] = B(q,i1); }
         MFEM_FOREACH_THREAD(j1,y,D1D)
         {
            real_t r_Bj[MQ1];
            for (int q = 0; q < Q1D; q++) { r_Bj[q] = B(q,j1); }

            real_t val = 0.0;
            for (int k1 = 0; k1 < Q1D; ++k1)
            {
               val += r_Bi[k1] * r_Bj[k1] * D(k1, e);
            }
            if (add)
            {
               M(i1, j1, e) += val;
            }
            else
            {
               M(i1, j1, e) = val;
            }
         }
      }
   });
}

template<int T_D1D = 0, int T_Q1D = 0>
inline void EAMassAssemble2D(const int NE,
                             const Array<real_t> &basis,
                             const Vector &padata,
                             Vector &eadata,
                             const bool add,
                             const int d1d = 0,
                             const int q1d = 0)
{
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   MFEM_VERIFY(D1D <= DeviceDofQuadLimits::Get().MAX_D1D, "");
   MFEM_VERIFY(Q1D <= DeviceDofQuadLimits::Get().MAX_Q1D, "");
   auto B = Reshape(basis.Read(), Q1D, D1D);
   auto D = Reshape(padata.Read(), Q1D, Q1D, NE);
   auto M = Reshape(add ? eadata.ReadWrite() : eadata.Write(), D1D, D1D, D1D, D1D,
                    NE);
   mfem::forall_2D(NE, D1D, D1D, [=] MFEM_HOST_DEVICE (int e)
   {
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      real_t r_B[MQ1][MD1];
      for (int d = 0; d < D1D; d++)
      {
         for (int q = 0; q < Q1D; q++)
         {
            r_B[q][d] = B(q,d);
         }
      }
      MFEM_SHARED real_t s_D[MQ1][MQ1];
      MFEM_FOREACH_THREAD(k1,x,Q1D)
      {
         MFEM_FOREACH_THREAD(k2,y,Q1D)
         {
            s_D[k1][k2] = D(k1,k2,e);
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(i1,x,D1D)
      {
         MFEM_FOREACH_THREAD(i2,y,D1D)
         {
            for (int j1 = 0; j1 < D1D; ++j1)
            {
               for (int j2 = 0; j2 < D1D; ++j2)
               {
                  real_t val = 0.0;
                  for (int k1 = 0; k1 < Q1D; ++k1)
                  {
                     for (int k2 = 0; k2 < Q1D; ++k2)
                     {
                        val += r_B[k1][i1] * r_B[k1][j1]
                               * r_B[k2][i2] * r_B[k2][j2]
                               * s_D[k1][k2];
                     }
                  }
                  if (add)
                  {
                     M(i1, i2, j1, j2, e) += val;
                  }
                  else
                  {
                     M(i1, i2, j1, j2, e) = val;
                  }
               }
            }
         }
      }
   });
}

template<int T_D1D = 0, int T_Q1D = 0>
inline void EAMassAssemble3D(const int NE,
                             const Array<real_t> &basis,
                             const Vector &padata,
                             Vector &eadata,
                             const bool add,
                             const int d1d = 0,
                             const int q1d = 0)
{
   const int D1D = T_D1D ? T_D1D : d1d;
   const int Q1D = T_Q1D ? T_Q1D : q1d;
   MFEM_VERIFY(D1D <= DeviceDofQuadLimits::Get().MAX_D1D, "");
   MFEM_VERIFY(Q1D <= DeviceDofQuadLimits::Get().MAX_Q1D, "");
   auto B = Reshape(basis.Read(), Q1D, D1D);
   auto D = Reshape(padata.Read(), Q1D, Q1D, Q1D, NE);
   auto M = Reshape(add ? eadata.ReadWrite() : eadata.Write(), D1D, D1D, D1D, D1D,
                    D1D, D1D, NE);
   mfem::forall_3D(NE, D1D, D1D, D1D, [=] MFEM_HOST_DEVICE (int e)
   {
      const int D1D = T_D1D ? T_D1D : d1d;
      const int Q1D = T_Q1D ? T_Q1D : q1d;
      constexpr int MD1 = T_D1D ? T_D1D : DofQuadLimits::MAX_D1D;
      constexpr int MQ1 = T_Q1D ? T_Q1D : DofQuadLimits::MAX_Q1D;
      constexpr int DQ = T_D1D * T_Q1D;

      // For quadratic and lower it's better to use registers but for higher-order you start to
      // spill and it's better to use shared memory
      constexpr bool USE_REG = DQ != 0 && DQ <= 12;
      constexpr int MD1r = USE_REG ? MD1 : 1;
      constexpr int MQ1r = USE_REG ? MQ1 : 1;
      constexpr int MD1s = USE_REG ? 1 : MD1;
      constexpr int MQ1s = USE_REG ? 1 : MQ1;

      MFEM_SHARED real_t s_B[MQ1s][MD1s];
      real_t r_B[MQ1r][MD1r];
      real_t (*l_B)[MD1] = nullptr;
      if (USE_REG)
      {
         for (int d = 0; d < D1D; d++)
         {
            for (int q = 0; q < Q1D; q++)
            {
               r_B[q][d] = B(q,d);
            }
         }
         l_B = (real_t (*)[MD1])r_B;
      }
      else
      {
         if (MFEM_THREAD_ID(z) == 0)
         {
            MFEM_FOREACH_THREAD(d,x,D1D)
            {
               MFEM_FOREACH_THREAD(q,y,Q1D)
               {
                  s_B[q][d] = B(q,d);
               }
            }
         }
         l_B = (real_t (*)[MD1])s_B;
      }

      MFEM_SHARED real_t s_D[MQ1][MQ1][MQ1];
      MFEM_FOREACH_THREAD(k1,x,Q1D)
      {
         MFEM_FOREACH_THREAD(k2,y,Q1D)
         {
            MFEM_FOREACH_THREAD(k3,z,Q1D)
            {
               s_D[k1][k2][k3] = D(k1,k2,k3,e);
            }
         }
      }
      MFEM_SYNC_THREAD;
      MFEM_FOREACH_THREAD(i1,x,D1D)
      {
         MFEM_FOREACH_THREAD(i2,y,D1D)
         {
            MFEM_FOREACH_THREAD(i3,z,D1D)
            {
               for (int j1 = 0; j1 < D1D; ++j1)
               {
                  for (int j2 = 0; j2 < D1D; ++j2)
                  {
                     for (int j3 = 0; j3 < D1D; ++j3)
                     {
                        real_t val = 0.0;
                        for (int k1 = 0; k1 < Q1D; ++k1)
                        {
                           for (int k2 = 0; k2 < Q1D; ++k2)
                           {
                              for (int k3 = 0; k3 < Q1D; ++k3)
                              {
                                 val += l_B[k1][i1] * l_B[k1][j1]
                                        * l_B[k2][i2] * l_B[k2][j2]
                                        * l_B[k3][i3] * l_B[k3][j3]
                                        * s_D[k1][k2][k3];
                              }
                           }
                        }
                        if (add)
                        {
                           M(i1, i2, i3, j1, j2, j3, e) += val;
                        }
                        else
                        {
                           M(i1, i2, i3, j1, j2, j3, e) = val;
                        }
                     }
                  }
               }
            }
         }
      }
   });
}

} // namespace internal

namespace
{
using ApplyKernelType = MassIntegrator::ApplyKernelType;
using DiagonalKernelType = MassIntegrator::DiagonalKernelType;
}

template<int DIM, int D1D, int Q1D>
ApplyKernelType MassIntegrator::ApplyPAKernels::Kernel()
{
   if constexpr (DIM == 1) { return internal::PAMassApply1D; }
   else if constexpr (DIM == 2) { return internal::SmemPAMassApply2D<D1D, Q1D>; }
   else if constexpr (DIM == 3)
   {
      constexpr int MDQ = D1D >= Q1D ? D1D : Q1D;
      // max 64 threads in z limit in cuda and hip
      if constexpr (MDQ > 0)
      {
         return internal::SmemPAMassApply3D<D1D, Q1D,
                internal::mass::NBZ3D(MDQ)>;
      }
   }
   else { MFEM_ABORT(""); }
   return nullptr;
}

inline ApplyKernelType MassIntegrator::ApplyPAKernels::Fallback(
   int dim, int, int)
{
   if (dim == 1) { return internal::PAMassApply1D; }
   else if (dim == 2) { return internal::PAMassApply2D; }
   else if (dim == 3) { return internal::PAMassApply3D; }
   else { MFEM_ABORT(""); }
   return nullptr;
}

template<int DIM, int D1D, int Q1D>
DiagonalKernelType MassIntegrator::DiagonalPAKernels::Kernel()
{
   if constexpr (DIM == 1) { return internal::PAMassAssembleDiagonal1D; }
   else if constexpr (DIM == 2) { return internal::SmemPAMassAssembleDiagonal2D<D1D, Q1D>; }
   else if constexpr (DIM == 3) { return internal::SmemPAMassAssembleDiagonal3D<D1D, Q1D>; }
   else { MFEM_ABORT(""); }
   return nullptr;
}

inline DiagonalKernelType MassIntegrator::DiagonalPAKernels::Fallback(
   int dim, int, int)
{
   if (dim == 1) { return internal::PAMassAssembleDiagonal1D; }
   else if (dim == 2) { return internal::PAMassAssembleDiagonal2D; }
   else if (dim == 3) { return internal::PAMassAssembleDiagonal3D; }
   else { MFEM_ABORT(""); }
   return nullptr;
}

/// \endcond DO_NOT_DOCUMENT

} // namespace mfem

#endif
