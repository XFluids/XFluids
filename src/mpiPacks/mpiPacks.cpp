#include "mpiPacks.h"
#include <iostream>

#ifndef MPI_DIR_SERIAL_TIMER
#define MPI_DIR_SERIAL_TIMER 1
#endif

#ifndef MPI_PAIR_SERIAL_SCHEDULE
#define MPI_PAIR_SERIAL_SCHEDULE 1
#endif

#ifndef MPI_BOCAST_TRUE
#define MPI_BOCAST_TRUE 1
#endif

MpiTrans::MpiTrans(Block &bl, BConditions const Boundarys[6])
{
	mx = bl.mx, my = bl.my, mz = bl.mz;
	// runtime determination if we are using float ou double (for MPI communication)
	data_type = typeid(1.0).name() == typeid(_DF(1.0)).name() ? mpiUtils::MpiComm::DOUBLE : mpiUtils::MpiComm::FLOAT;
	// check that parameters are consistent
	bool error = false;
	error |= (mx < 1);
	error |= (my < 1);
	error |= (mz < 1);
	// get world communicator size and check it is consistent with mesh grid sizes
	MPI_Comm_group(MPI_COMM_WORLD, &comm_world);
	nProcs = MpiComm::world().getNProc();
	if (nProcs != mx * my * mz)
	{
		std::cerr << "ERROR: mx * my * mz = " << mx * my * mz << " must match with nRanks given to mpirun !!!\n";
		abort();
	}
	communicator = new MpiCommCart(mx, my, mz, MPI_CART_PERIODIC_TRUE, MPI_REORDER_TRUE);

	// get my MPI rank inside topology    // get my MPI rank inside topology
	myRank = communicator->getRank();
	{
		// get coordinates of myRank inside topology
		// myMpiPos[0] is between 0 and mx-1 // myMpiPos[1] is between 0 and my-1 // myMpiPos[2] is between 0 and mz-1
		int mpiPos[3] = {0, 0, 0};
		communicator->getMyCoords(&mpiPos[0]);
		bl.myMpiPos_x = mpiPos[0];
		bl.myMpiPos_y = mpiPos[1];
		bl.myMpiPos_z = mpiPos[2];
	}

	// compute MPI ranks of our neighbors and set default boundary condition types
	nNeighbors = 2 * (bl.DimX + bl.DimY + bl.DimZ);
	neighborsRank[X_MIN] = (bl.DimX) ? communicator->getNeighborRank<X_MIN>() : 0;
	neighborsRank[X_MAX] = (bl.DimX) ? communicator->getNeighborRank<X_MAX>() : 0;
	neighborsRank[Y_MIN] = (bl.DimY) ? communicator->getNeighborRank<Y_MIN>() : 0;
	neighborsRank[Y_MAX] = (bl.DimY) ? communicator->getNeighborRank<Y_MAX>() : 0;
	neighborsRank[Z_MIN] = (bl.DimZ) ? communicator->getNeighborRank<Z_MIN>() : 0;
	neighborsRank[Z_MAX] = (bl.DimZ) ? communicator->getNeighborRank<Z_MAX>() : 0;

	neighborsBC[X_MIN] = (bl.DimX) ? BC_COPY : BC_UNDEFINED;
	neighborsBC[X_MAX] = (bl.DimX) ? BC_COPY : BC_UNDEFINED;
	neighborsBC[Y_MIN] = (bl.DimY) ? BC_COPY : BC_UNDEFINED;
	neighborsBC[Y_MAX] = (bl.DimY) ? BC_COPY : BC_UNDEFINED;
	neighborsBC[Z_MIN] = (bl.DimZ) ? BC_COPY : BC_UNDEFINED;
	neighborsBC[Z_MAX] = (bl.DimZ) ? BC_COPY : BC_UNDEFINED;

	// Identify outside boundaries for mpi rank at edge of each direction in all mpi nRanks world
	// When multi-rank + Periodic BC: keep BC_COPY so MPI cart topology (periodic=true) handles wrap-around
	// When single-rank + Periodic BC: fall through to local Periodic mirror (correct for single domain)
	if (bl.DimX)
	{
		if (bl.myMpiPos_x == 0) // X_MIN boundary
			neighborsBC[X_MIN] = (mx > 1 && Boundarys[XMIN] == Periodic) ? BC_COPY : Boundarys[XMIN];
		if (bl.myMpiPos_x == mx - 1) // X_MAX boundary
			neighborsBC[X_MAX] = (mx > 1 && Boundarys[XMAX] == Periodic) ? BC_COPY : Boundarys[XMAX];
	}
	if (bl.DimY)
	{
		if (bl.myMpiPos_y == 0) // Y_MIN boundary
			neighborsBC[Y_MIN] = (my > 1 && Boundarys[YMIN] == Periodic) ? BC_COPY : Boundarys[YMIN];
		if (bl.myMpiPos_y == my - 1) // Y_MAX boundary
			neighborsBC[Y_MAX] = (my > 1 && Boundarys[YMAX] == Periodic) ? BC_COPY : Boundarys[YMAX];
	}
	if (bl.DimZ)
	{
		if (bl.myMpiPos_z == 0) // Z_MIN boundary
			neighborsBC[Z_MIN] = (mz > 1 && Boundarys[ZMIN] == Periodic) ? BC_COPY : Boundarys[ZMIN];
		if (bl.myMpiPos_z == mz - 1) // Z_MAX boundary
			neighborsBC[Z_MAX] = (mz > 1 && Boundarys[ZMAX] == Periodic) ? BC_COPY : Boundarys[ZMAX];
	}
	// block in mpiPacks
	mbl = bl;
} // MpiTrans::MpiTrans
// =======================================================
// =======================================================
int MpiTrans::Get_RankGroupXY(MPI_Group &group, const int posx, const int posy)
{
	int *members = new int[mz], coords[3];
	for (size_t k = 0; k < mz; k++)
	{
		coords[0] = posx, coords[1] = posy, coords[2] = k;
		members[k] = communicator->getCartRank(coords);
	}

	MPI_Group_incl(comm_world, mz, members, &group);
	return members[0];
} // MPI_Group MpiTrans::Get_RankGroupXY
// =======================================================
// =======================================================
int MpiTrans::Get_RankGroupXZ(MPI_Group &group, const int posx, const int posz)
{
	int *members = new int[my], coords[3];
	for (size_t j = 0; j < my; j++)
	{
		coords[0] = posx, coords[1] = j, coords[2] = posz;
		members[j] = communicator->getCartRank(coords);
	}

	MPI_Group_incl(comm_world, my, members, &group);
	return members[0];
} // MPI_Group MpiTrans::Get_RankGroupXZ
// =======================================================
// =======================================================
int MpiTrans::Get_RankGroupYZ(MPI_Group &group, const int posy, const int posz)
{
	int *members = new int[mx], coords[3];
	for (size_t i = 0; i < mx; i++)
	{
		coords[0] = i, coords[1] = posy, coords[2] = posz;
		members[i] = communicator->getCartRank(coords);
	}

	MPI_Group_incl(comm_world, mx, members, &group);
	return members[0];
} // MPI_Group MpiTrans::Get_RankGroupXY
// =======================================================
// =======================================================
void MpiTrans::Get_RankGroupX(MPI_Group &group, const int pos)
{
	int size = my * mz, *members = new int[size], coords[3];
	for (size_t j = 0; j < my; j++)
		for (size_t k = 0; k < mz; k++)
		{
			coords[0] = pos, coords[1] = j, coords[2] = k;
			members[j * mz + k] = communicator->getCartRank(coords);
		}

	MPI_Group_incl(comm_world, size, members, &group);
} // MPI_Group MpiTrans::Get_RankGroupX
// =======================================================
// =======================================================
void MpiTrans::Get_RankGroupY(MPI_Group &group, const int pos)
{
	int size = mx * mz, *members = new int[size], coords[3];
	for (size_t i = 0; i < mx; i++)
		for (size_t k = 0; k < mz; k++)
		{
			coords[0] = i, coords[1] = pos, coords[2] = k;
			members[i * mz + k] = communicator->getCartRank(coords);
		}

	MPI_Group_incl(comm_world, size, members, &group);
} // MPI_Group MpiTrans::Get_RankGroupY
// =======================================================
// =======================================================
void MpiTrans::Get_RankGroupZ(MPI_Group &group, const int pos)
{
	int size = mx * my, *members = new int[size], coords[3];
	for (size_t i = 0; i < mx; i++)
		for (size_t j = 0; j < my; j++)
		{
			coords[0] = i, coords[1] = j, coords[2] = pos;
			members[i * my + j] = communicator->getCartRank(coords);
		}

	MPI_Group_incl(comm_world, size, members, &group);
} // MPI_Group MpiTrans::Get_RankGroupZ
  // =======================================================
  // =======================================================
void MpiTrans::BocastGroup2All(void *target, int type, int *group_ranks)
{
	int root, maybe_root = group_ranks[myRank] >= 0 ? myRank : -1;

	communicator->allReduce(&maybe_root, &root, 1, mpiUtils::MpiComm::INT, mpiUtils::MpiComm::MAX);
	if (root >= 0)
		communicator->bcast(&target, 1, type, root);
}
// =======================================================
// =======================================================
void MpiTrans::allReduce(void *input, void *result, int inputCount, int type, int op, MPI_Comm group_comm)
{
	MPI_Op mpiOp = communicator->getOp(op);
	MPI_Datatype mpiType = communicator->getDataType(type);
	MPI_Allreduce(input, result, inputCount, mpiType, mpiOp, group_comm);
}
// =======================================================
// =======================================================
void MpiTrans::GroupallReduce(void *input, void *result, int inputCount, int type, int op, int *group_ranks, bool bocast)
{
	MPI_Comm group_comm;
	MPI_Group comm_group, mgroup;
	MPI_Op mpiOp = communicator->getOp(op);
	MPI_Datatype mpiType = communicator->getDataType(type);
	std::vector<int> ranks;
	for (size_t nn = 0; nn < nProcs; nn++)
		if (group_ranks[nn] >= 0)
			ranks.push_back(group_ranks[nn]);

	MPI_Comm_group(MPI_COMM_WORLD, &comm_group);					 // call in all ranks
	MPI_Group_incl(comm_group, ranks.size(), ranks.data(), &mgroup); // call in all ranks
	MPI_Comm_create(MPI_COMM_WORLD, mgroup, &group_comm);			 // call in all ranks

	if (group_ranks[myRank] >= 0)
		MPI_Allreduce(input, result, inputCount, mpiType, mpiOp, group_comm); // call in rank of std::vector<int> &ranks

	// std::cout << group_ranks[0] << " " << group_ranks[1] << " " << group_ranks[2] << " " << group_ranks[3] << std::endl;

	if (bocast && !ranks.empty())
		BocastGroup2All(result, type, group_ranks);

	// MPI_Group_free(&mgroup);
	// MPI_Group_free(&comm_group);
	// MPI_Comm_free(&group_comm);
}
// =======================================================
// =======================================================
long double MpiTrans::AllocMemory(middle::device_t &q, Block &bl, const int N)
{
	long double temp = 0.0;
	if (N != 0)
	{
#ifndef EXPLICIT_ALLOC
		h_mpiData = middle::MallocHost<MpiData>(h_mpiData, 1, q);
#endif // end EXPLICIT_ALLOC
		if (bl.DimX)
		{
			Ghost_CellSz_x = bl.Bwidth_X * bl.Ymax * bl.Zmax * N;
			// Ghost_DataSz_x = Ghost_CellSz_x * sizeof(real_t);
			temp += Ghost_CellSz_x * sizeof(real_t) * 4.0 / 1024.0 / 1024.0;
// =======================================================
#ifdef EXPLICIT_ALLOC
			// =======================================================
#ifndef AWARE_MPI
			h_mpiData.TransBufSend_xmin = middle::MallocHost<real_t>(h_mpiData.TransBufSend_xmin, Ghost_CellSz_x, q);
			h_mpiData.TransBufRecv_xmin = middle::MallocHost<real_t>(h_mpiData.TransBufRecv_xmin, Ghost_CellSz_x, q);
			h_mpiData.TransBufRecv_xmax = middle::MallocHost<real_t>(h_mpiData.TransBufRecv_xmax, Ghost_CellSz_x, q);
			h_mpiData.TransBufSend_xmax = middle::MallocHost<real_t>(h_mpiData.TransBufSend_xmax, Ghost_CellSz_x, q);
#endif // end AWARE_MPI
			d_mpiData.TransBufSend_xmin = middle::MallocDevice<real_t>(d_mpiData.TransBufSend_xmin, Ghost_CellSz_x, q);
			d_mpiData.TransBufRecv_xmin = middle::MallocDevice<real_t>(d_mpiData.TransBufRecv_xmin, Ghost_CellSz_x, q);
			d_mpiData.TransBufRecv_xmax = middle::MallocDevice<real_t>(d_mpiData.TransBufRecv_xmax, Ghost_CellSz_x, q);
			d_mpiData.TransBufSend_xmax = middle::MallocDevice<real_t>(d_mpiData.TransBufSend_xmax, Ghost_CellSz_x, q);
			// =======================================================
#else
			h_mpiData->TransBufSend_xmin = middle::MallocHost<real_t>(h_mpiData->TransBufSend_xmin, Ghost_CellSz_x, q);
			h_mpiData->TransBufRecv_xmin = middle::MallocHost<real_t>(h_mpiData->TransBufRecv_xmin, Ghost_CellSz_x, q);
			h_mpiData->TransBufRecv_xmax = middle::MallocHost<real_t>(h_mpiData->TransBufRecv_xmax, Ghost_CellSz_x, q);
			h_mpiData->TransBufSend_xmax = middle::MallocHost<real_t>(h_mpiData->TransBufSend_xmax, Ghost_CellSz_x, q);
#endif // end EXPLICIT_ALLOC
	   // =======================================================
		}

		if (bl.DimY)
		{
			Ghost_CellSz_y = bl.Bwidth_Y * bl.Xmax * bl.Zmax * N;
			// Ghost_DataSz_y = Ghost_CellSz_y * sizeof(real_t);
			temp += Ghost_CellSz_y * sizeof(real_t) * 4.0 / 1024.0 / 1024.0;
// =======================================================
#ifdef EXPLICIT_ALLOC
			// =======================================================
#ifndef AWARE_MPI
			h_mpiData.TransBufSend_ymin = middle::MallocHost<real_t>(h_mpiData.TransBufSend_ymin, Ghost_CellSz_y, q);
			h_mpiData.TransBufRecv_ymin = middle::MallocHost<real_t>(h_mpiData.TransBufRecv_ymin, Ghost_CellSz_y, q);
			h_mpiData.TransBufRecv_ymax = middle::MallocHost<real_t>(h_mpiData.TransBufRecv_ymax, Ghost_CellSz_y, q);
			h_mpiData.TransBufSend_ymax = middle::MallocHost<real_t>(h_mpiData.TransBufSend_ymax, Ghost_CellSz_y, q);
#endif // end AWARE_MPI
			d_mpiData.TransBufSend_ymin = middle::MallocDevice<real_t>(d_mpiData.TransBufSend_ymin, Ghost_CellSz_y, q);
			d_mpiData.TransBufRecv_ymin = middle::MallocDevice<real_t>(d_mpiData.TransBufRecv_ymin, Ghost_CellSz_y, q);
			d_mpiData.TransBufRecv_ymax = middle::MallocDevice<real_t>(d_mpiData.TransBufRecv_ymax, Ghost_CellSz_y, q);
			d_mpiData.TransBufSend_ymax = middle::MallocDevice<real_t>(d_mpiData.TransBufSend_ymax, Ghost_CellSz_y, q);
			// =======================================================
#else
			h_mpiData->TransBufSend_ymin = middle::MallocHost<real_t>(h_mpiData->TransBufSend_ymin, Ghost_CellSz_y, q); // static_cast<real_t *>(sycl::malloc_host(Ghost_DataSz_y, q));
			h_mpiData->TransBufRecv_ymin = middle::MallocHost<real_t>(h_mpiData->TransBufRecv_ymin, Ghost_CellSz_y, q); // static_cast<real_t *>(sycl::malloc_host(Ghost_DataSz_y, q));
			h_mpiData->TransBufRecv_ymax = middle::MallocHost<real_t>(h_mpiData->TransBufRecv_ymax, Ghost_CellSz_y, q); // static_cast<real_t *>(sycl::malloc_host(Ghost_DataSz_y, q));
			h_mpiData->TransBufSend_ymax = middle::MallocHost<real_t>(h_mpiData->TransBufSend_ymax, Ghost_CellSz_y, q); // static_cast<real_t *>(sycl::malloc_host(Ghost_DataSz_y, q));
#endif // end EXPLICIT_ALLOC
	   // ======================================================
		}

		if (bl.DimZ)
		{
			Ghost_CellSz_z = bl.Bwidth_Z * bl.Xmax * bl.Ymax * N;
			// Ghost_DataSz_z = Ghost_CellSz_z * sizeof(real_t);
			temp += Ghost_CellSz_z * sizeof(real_t) * 4.0 / 1024.0 / 1024.0;
// =======================================================
#ifdef EXPLICIT_ALLOC
			// =======================================================
#ifndef AWARE_MPI
			h_mpiData.TransBufSend_zmin = middle::MallocHost<real_t>(h_mpiData.TransBufSend_zmin, Ghost_CellSz_z, q);
			h_mpiData.TransBufRecv_zmin = middle::MallocHost<real_t>(h_mpiData.TransBufRecv_zmin, Ghost_CellSz_z, q);
			h_mpiData.TransBufRecv_zmax = middle::MallocHost<real_t>(h_mpiData.TransBufRecv_zmax, Ghost_CellSz_z, q);
			h_mpiData.TransBufSend_zmax = middle::MallocHost<real_t>(h_mpiData.TransBufSend_zmax, Ghost_CellSz_z, q);
#endif // end AWARE_MPI
			d_mpiData.TransBufSend_zmin = middle::MallocDevice<real_t>(d_mpiData.TransBufSend_zmin, Ghost_CellSz_z, q);
			d_mpiData.TransBufRecv_zmin = middle::MallocDevice<real_t>(d_mpiData.TransBufRecv_zmin, Ghost_CellSz_z, q);
			d_mpiData.TransBufRecv_zmax = middle::MallocDevice<real_t>(d_mpiData.TransBufRecv_zmax, Ghost_CellSz_z, q);
			d_mpiData.TransBufSend_zmax = middle::MallocDevice<real_t>(d_mpiData.TransBufSend_zmax, Ghost_CellSz_z, q);
			// =======================================================
#else
			h_mpiData->TransBufSend_zmin = middle::MallocHost<real_t>(h_mpiData->TransBufSend_zmin, Ghost_CellSz_z, q); // static_cast<real_t *>(sycl::malloc_host(Ghost_DataSz_z, q));
			h_mpiData->TransBufRecv_zmin = middle::MallocHost<real_t>(h_mpiData->TransBufRecv_zmin, Ghost_CellSz_z, q); // static_cast<real_t *>(sycl::malloc_host(Ghost_DataSz_z, q));
			h_mpiData->TransBufRecv_zmax = middle::MallocHost<real_t>(h_mpiData->TransBufRecv_zmax, Ghost_CellSz_z, q); // static_cast<real_t *>(sycl::malloc_host(Ghost_DataSz_z, q));
			h_mpiData->TransBufSend_zmax = middle::MallocHost<real_t>(h_mpiData->TransBufSend_zmax, Ghost_CellSz_z, q); // static_cast<real_t *>(sycl::malloc_host(Ghost_DataSz_z, q));
#endif // end EXPLICIT_ALLOC
	   // ======================================================
		}

#ifndef EXPLICIT_ALLOC
		d_mpiData = middle::MallocDevice<MpiData>(d_mpiData, 1, q);
		middle::MemCpy(d_mpiData, h_mpiData, sizeof(MpiData), q, middle::MemCpy_t::HtD);
// #else
// ======================================================
// #ifdef AWARE_MPI // needn't host buffer for aware-mpi enabled, only explicit alloc needed
//         middle::Free(h_mpiData.TransBufSend_xmin, q);
//         middle::Free(h_mpiData.TransBufRecv_xmin, q);
//         middle::Free(h_mpiData.TransBufRecv_xmax, q);
//         middle::Free(h_mpiData.TransBufSend_xmax, q);
//         middle::Free(h_mpiData.TransBufSend_ymin, q);
//         middle::Free(h_mpiData.TransBufRecv_ymin, q);
//         middle::Free(h_mpiData.TransBufRecv_ymax, q);
//         middle::Free(h_mpiData.TransBufSend_ymax, q);
//         middle::Free(h_mpiData.TransBufSend_zmin, q);
//         middle::Free(h_mpiData.TransBufRecv_zmin, q);
//         middle::Free(h_mpiData.TransBufRecv_zmax, q);
//         middle::Free(h_mpiData.TransBufSend_zmax, q);
// #endif // AWARE_MPI
// ======================================================
#endif // end EXPLICIT_ALLOC
	}
	return temp;
} // MpiTrans::AllocMem
// =======================================================
// =======================================================
#ifdef EXPLICIT_ALLOC
void MpiTrans::MpiBufCpy(MpiData dest, MpiData src, middle::device_t &q)
{
	if (mbl.DimX)
	{
		middle::MemCpy<real_t>(dest.TransBufSend_xmin, src.TransBufSend_xmin, Ghost_CellSz_x, q);
		middle::MemCpy<real_t>(dest.TransBufRecv_xmin, src.TransBufRecv_xmin, Ghost_CellSz_x, q);
		middle::MemCpy<real_t>(dest.TransBufRecv_xmax, src.TransBufRecv_xmax, Ghost_CellSz_x, q);
		middle::MemCpy<real_t>(dest.TransBufSend_xmax, src.TransBufSend_xmax, Ghost_CellSz_x, q);
	}

	if (mbl.DimY)
	{
		middle::MemCpy<real_t>(dest.TransBufSend_ymin, src.TransBufSend_ymin, Ghost_CellSz_y, q);
		middle::MemCpy<real_t>(dest.TransBufRecv_ymin, src.TransBufRecv_ymin, Ghost_CellSz_y, q);
		middle::MemCpy<real_t>(dest.TransBufRecv_ymax, src.TransBufRecv_ymax, Ghost_CellSz_y, q);
		middle::MemCpy<real_t>(dest.TransBufSend_ymax, src.TransBufSend_ymax, Ghost_CellSz_y, q);
	}

	if (mbl.DimZ)
	{
		middle::MemCpy<real_t>(dest.TransBufSend_zmin, src.TransBufSend_zmin, Ghost_CellSz_z, q);
		middle::MemCpy<real_t>(dest.TransBufRecv_zmin, src.TransBufRecv_zmin, Ghost_CellSz_z, q);
		middle::MemCpy<real_t>(dest.TransBufRecv_zmax, src.TransBufRecv_zmax, Ghost_CellSz_z, q);
		middle::MemCpy<real_t>(dest.TransBufSend_zmax, src.TransBufSend_zmax, Ghost_CellSz_z, q);
	}
}
#endif // end EXPLICIT_ALLOC
// =======================================================
// =======================================================
void MpiTrans::MpiTransBuf(middle::device_t &q, Direction Dir)
{
	if (nProcs <= 1) return;
#ifdef EXPLICIT_ALLOC
// =======================================================
#ifndef AWARE_MPI
	MpiBufCpy(h_mpiData, d_mpiData, q);
#endif // end AWARE_MPI
// =======================================================
#else
	middle::MemCpy(h_mpiData, d_mpiData, sizeof(MpiData), q, middle::MemCpy_t::DtH); // q.memcpy(h_mpiData, d_mpiData, sizeof(MpiData));
#endif // end EXPLICIT_ALLOC

	switch (Dir)
	{
	case XDIR:
	{
#ifdef EXPLICIT_ALLOC
// =======================================================
#ifndef AWARE_MPI
		real_t *inptr_TransBufSend_xmin = h_mpiData.TransBufSend_xmin;
		real_t *inptr_TransBufSend_xmax = h_mpiData.TransBufSend_xmax;
		real_t *inptr_TransBufRecv_xmin = h_mpiData.TransBufRecv_xmin;
		real_t *inptr_TransBufRecv_xmax = h_mpiData.TransBufRecv_xmax;
#else
		real_t *inptr_TransBufSend_xmin = d_mpiData.TransBufSend_xmin;
		real_t *inptr_TransBufSend_xmax = d_mpiData.TransBufSend_xmax;
		real_t *inptr_TransBufRecv_xmin = d_mpiData.TransBufRecv_xmin;
		real_t *inptr_TransBufRecv_xmax = d_mpiData.TransBufRecv_xmax;
#endif // end AWARE_MPI
// =======================================================
#else

		// =======================================================
		// #ifndef AWARE_MPI

		real_t *inptr_TransBufSend_xmin = h_mpiData->TransBufSend_xmin;
		real_t *inptr_TransBufSend_xmax = h_mpiData->TransBufSend_xmax;
		real_t *inptr_TransBufRecv_xmin = h_mpiData->TransBufRecv_xmin;
		real_t *inptr_TransBufRecv_xmax = h_mpiData->TransBufRecv_xmax;

// #else
// #define inptr_TransBufSend_xmin d_mpiData->TransBufSend_xmin
// #define inptr_TransBufSend_xmax d_mpiData->TransBufSend_xmax
// #define inptr_TransBufRecv_xmin d_mpiData->TransBufRecv_xmin
// #define inptr_TransBufRecv_xmax d_mpiData->TransBufRecv_xmax
// #endif // end AWARE_MPI
// =======================================================
#endif // end EXPLICIT_ALLOC
		communicator->sendrecv(inptr_TransBufSend_xmin, Ghost_CellSz_x, data_type, neighborsRank[X_MIN], 100,
							   inptr_TransBufRecv_xmax, Ghost_CellSz_x, data_type, neighborsRank[X_MAX], 100);
		communicator->sendrecv(inptr_TransBufSend_xmax, Ghost_CellSz_x, data_type, neighborsRank[X_MAX], 200,
							   inptr_TransBufRecv_xmin, Ghost_CellSz_x, data_type, neighborsRank[X_MIN], 200);
	}
	break;

	case YDIR:
	{
#ifdef EXPLICIT_ALLOC
// =======================================================
#ifndef AWARE_MPI
		real_t *inptr_TransBufSend_ymin = h_mpiData.TransBufSend_ymin;
		real_t *inptr_TransBufSend_ymax = h_mpiData.TransBufSend_ymax;
		real_t *inptr_TransBufRecv_ymin = h_mpiData.TransBufRecv_ymin;
		real_t *inptr_TransBufRecv_ymax = h_mpiData.TransBufRecv_ymax;
#else
		real_t *inptr_TransBufSend_ymin = d_mpiData.TransBufSend_ymin;
		real_t *inptr_TransBufSend_ymax = d_mpiData.TransBufSend_ymax;
		real_t *inptr_TransBufRecv_ymin = d_mpiData.TransBufRecv_ymin;
		real_t *inptr_TransBufRecv_ymax = d_mpiData.TransBufRecv_ymax;
#endif // end AWARE_MPI
// =======================================================
#else
		// =======================================================
		// #ifndef AWARE_MPI
		real_t *inptr_TransBufSend_ymin = h_mpiData->TransBufSend_ymin;
		real_t *inptr_TransBufSend_ymax = h_mpiData->TransBufSend_ymax;
		real_t *inptr_TransBufRecv_ymin = h_mpiData->TransBufRecv_ymin;
		real_t *inptr_TransBufRecv_ymax = h_mpiData->TransBufRecv_ymax;
// #else
// #define inptr_TransBufSend_ymin d_mpiData->TransBufSend_ymin
// #define inptr_TransBufSend_ymax d_mpiData->TransBufSend_ymax
// #define inptr_TransBufRecv_ymin d_mpiData->TransBufRecv_ymin
// #define inptr_TransBufRecv_ymax d_mpiData->TransBufRecv_ymax
// #endif // end AWARE_MPI
// =======================================================
#endif // end EXPLICIT_ALLOC

		communicator->sendrecv(inptr_TransBufSend_ymin, Ghost_CellSz_y, data_type, neighborsRank[Y_MIN], 100,
							   inptr_TransBufRecv_ymax, Ghost_CellSz_y, data_type, neighborsRank[Y_MAX], 100);
		communicator->sendrecv(inptr_TransBufSend_ymax, Ghost_CellSz_y, data_type, neighborsRank[Y_MAX], 200,
							   inptr_TransBufRecv_ymin, Ghost_CellSz_y, data_type, neighborsRank[Y_MIN], 200);
	}
	break;

	case ZDIR:
	{
#ifdef EXPLICIT_ALLOC
// =======================================================
#ifndef AWARE_MPI
		real_t *inptr_TransBufSend_zmin = h_mpiData.TransBufSend_zmin;
		real_t *inptr_TransBufSend_zmax = h_mpiData.TransBufSend_zmax;
		real_t *inptr_TransBufRecv_zmin = h_mpiData.TransBufRecv_zmin;
		real_t *inptr_TransBufRecv_zmax = h_mpiData.TransBufRecv_zmax;
#else
		real_t *inptr_TransBufSend_zmin = d_mpiData.TransBufSend_zmin;
		real_t *inptr_TransBufSend_zmax = d_mpiData.TransBufSend_zmax;
		real_t *inptr_TransBufRecv_zmin = d_mpiData.TransBufRecv_zmin;
		real_t *inptr_TransBufRecv_zmax = d_mpiData.TransBufRecv_zmax;
#endif // end AWARE_MPI
// =======================================================
#else
		// =======================================================
		// #ifndef AWARE_MPI
		real_t *inptr_TransBufSend_zmin = h_mpiData->TransBufSend_zmin;
		real_t *inptr_TransBufSend_zmax = h_mpiData->TransBufSend_zmax;
		real_t *inptr_TransBufRecv_zmin = h_mpiData->TransBufRecv_zmin;
		real_t *inptr_TransBufRecv_zmax = h_mpiData->TransBufRecv_zmax;
// #else
// #define inptr_TransBufSend_zmin d_mpiData->TransBufSend_zmin
// #define inptr_TransBufSend_zmax d_mpiData->TransBufSend_zmax
// #define inptr_TransBufRecv_zmin d_mpiData->TransBufRecv_zmin
// #define inptr_TransBufRecv_zmax d_mpiData->TransBufRecv_zmax
// #endif // end AWARE_MPI
// =======================================================
#endif // end EXPLICIT_ALLOC

		communicator->sendrecv(inptr_TransBufSend_zmin, Ghost_CellSz_z, data_type, neighborsRank[Z_MIN], 100,
							   inptr_TransBufRecv_zmax, Ghost_CellSz_z, data_type, neighborsRank[Z_MAX], 100);
		communicator->sendrecv(inptr_TransBufSend_zmax, Ghost_CellSz_z, data_type, neighborsRank[Z_MAX], 200,
							   inptr_TransBufRecv_zmin, Ghost_CellSz_z, data_type, neighborsRank[Z_MIN], 200);
	}
	break;
	} // end switch()

#ifdef EXPLICIT_ALLOC
// =======================================================
#ifndef AWARE_MPI
	MpiBufCpy(d_mpiData, h_mpiData, q);
#endif // end AWARE_MPI
// =======================================================
#else
	middle::MemCpy(d_mpiData, h_mpiData, sizeof(MpiData), q, middle::MemCpy_t::HtD); // q.memcpy(d_mpiData, h_mpiData, sizeof(MpiData));
#endif // end EXPLICIT_ALLOC
}

// =======================================================
// Non-blocking MPI: sendrecv X/Y/Z simultaneously
// =======================================================
void MpiTrans::MpiTransBufAll(middle::device_t &q
#if defined(USE_MPI) && MPI_TIMING_DETAIL
                              , double *dir_time, double *dir_bytes,
                              double *face_time, double *face_bytes,
                              double *sync_wait_time, double *post_sync_wait_time
#endif
                              )
{
	if (nProcs <= 1) return;
#if defined(USE_MPI) && MPI_TIMING_DETAIL
	if (sync_wait_time) *sync_wait_time = 0.0;
	if (post_sync_wait_time) *post_sync_wait_time = 0.0;
	if (dir_time)
		for (int d = 0; d < 3; ++d) dir_time[d] = 0.0;
	if (dir_bytes)
		for (int d = 0; d < 3; ++d) dir_bytes[d] = 0.0;
	if (face_time)
		for (int f = 0; f < 6; ++f) face_time[f] = 0.0;
	if (face_bytes)
		for (int f = 0; f < 6; ++f) face_bytes[f] = 0.0;
#endif
#ifdef AWARE_MPI
	{
		static bool warned_gpu_aware_self_send = false;
		if (!warned_gpu_aware_self_send)
		{
			const char *face_names[6] = {"XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"};
			bool found_self_send = false;
			for (int face = 0; face < 6; ++face)
			{
				if (neighborsBC[face] == BC_COPY && neighborsRank[face] == myRank)
				{
					if (!found_self_send)
					{
						std::cerr
							<< "WARNING: GPU-aware MPI self-send/self-recv detected on rank "
							<< myRank << ". Device pointers may be passed to MPI with source/destination "
							<< "equal to the same rank, which can be extremely slow on some MPI runtimes.\n";
						found_self_send = true;
					}
					std::cerr
						<< "         face=" << face_names[face]
						<< ", neighborRank=" << neighborsRank[face]
						<< ", mpi grid=(" << mx << "," << my << "," << mz << ")"
						<< ", local mpi pos=(" << mbl.myMpiPos_x << "," << mbl.myMpiPos_y << "," << mbl.myMpiPos_z << ")\n";
				}
			}
			if (found_self_send)
			{
				std::cerr
					<< "         Check MPI decomposition and boundary logic. A direction with only one MPI rank "
					<< "should usually use local boundary handling instead of MPI BC_COPY.\n";
				warned_gpu_aware_self_send = true;
			}
		}
	}
#endif
	#ifdef EXPLICIT_ALLOC
// =======================================================
#ifndef AWARE_MPI
	MpiBufCpy(h_mpiData, d_mpiData, q);
#endif // end AWARE_MPI
// =======================================================
#else
	middle::MemCpy(h_mpiData, d_mpiData, sizeof(MpiData), q, middle::MemCpy_t::DtH);
#endif // end EXPLICIT_ALLOC

	MPI_Datatype mpiType = communicator->getDataType(data_type);
	const int MAX_REQS = 12;
	MPI_Request reqs[MAX_REQS];
	int n = 0;
	int dir_start[3] = {-1, -1, -1};
	int dir_count[3] = {0, 0, 0};
#if defined(USE_MPI) && MPI_TIMING_DETAIL
	int face_start[6] = {-1, -1, -1, -1, -1, -1};
	int face_count[6] = {0, 0, 0, 0, 0, 0};
	double dir_timer_start[3] = {0.0, 0.0, 0.0};
	auto wait_dir_and_record_faces = [&](int dir, int face0, int face1) {
		if (dir_count[dir] <= 0) return;
		if (!face_time)
		{
			MPI_Waitall(dir_count[dir], reqs + dir_start[dir], MPI_STATUSES_IGNORE);
			if (dir_time) dir_time[dir] += MPI_Wtime() - dir_timer_start[dir];
			return;
		}

		bool done0 = (face_count[face0] == 0);
		bool done1 = (face_count[face1] == 0);
		while (!done0 || !done1)
		{
			if (!done0)
			{
				int flag = 0;
				MPI_Testall(face_count[face0], reqs + face_start[face0], &flag, MPI_STATUSES_IGNORE);
				if (flag)
				{
					face_time[face0] += MPI_Wtime() - dir_timer_start[dir];
					done0 = true;
				}
			}
			if (!done1)
			{
				int flag = 0;
				MPI_Testall(face_count[face1], reqs + face_start[face1], &flag, MPI_STATUSES_IGNORE);
				if (flag)
				{
					face_time[face1] += MPI_Wtime() - dir_timer_start[dir];
					done1 = true;
				}
			}
		}
		if (dir_time) dir_time[dir] += MPI_Wtime() - dir_timer_start[dir];
	};
#endif

	auto run_pair_serial_schedule = [&](int dir, int ranks, int coord, int min_face, int max_face, auto post_face) {
		if (ranks <= 1) return;
		int phases = ranks;
		if (ranks == 2)
			phases = 1;
		else if ((ranks % 2) == 0)
			phases = 2;

		for (int phase = 0; phase < phases; ++phase)
		{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			double phase_start = MPI_Wtime();
#endif
			int phase_req_start = n;
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			int posted_faces[2] = {-1, -1};
			int n_posted_faces = 0;
#endif

			if (ranks == 2)
			{
				if (neighborsBC[min_face] == BC_COPY)
				{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
					posted_faces[n_posted_faces++] = min_face;
#endif
					post_face(min_face);
				}
				if (neighborsBC[max_face] == BC_COPY)
				{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
					posted_faces[n_posted_faces++] = max_face;
#endif
					post_face(max_face);
				}
			}
			else if ((ranks % 2) == 0)
			{
				if ((coord % 2) == phase && neighborsBC[max_face] == BC_COPY)
				{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
					posted_faces[n_posted_faces++] = max_face;
#endif
					post_face(max_face);
				}
				else if ((((coord - 1 + ranks) % ranks) % 2) == phase && neighborsBC[min_face] == BC_COPY)
				{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
					posted_faces[n_posted_faces++] = min_face;
#endif
					post_face(min_face);
				}
			}
			else
			{
				int edge_start = phase;
				int edge_end = (phase + 1) % ranks;
				if (coord == edge_start && neighborsBC[max_face] == BC_COPY)
				{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
					posted_faces[n_posted_faces++] = max_face;
#endif
					post_face(max_face);
				}
				else if (coord == edge_end && neighborsBC[min_face] == BC_COPY)
				{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
					posted_faces[n_posted_faces++] = min_face;
#endif
					post_face(min_face);
				}
			}

			int phase_count = n - phase_req_start;
			if (phase_count > 0)
			{
				MPI_Waitall(phase_count, reqs + phase_req_start, MPI_STATUSES_IGNORE);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
				double elapsed = MPI_Wtime() - phase_start;
				if (dir_time) dir_time[dir] += elapsed;
				if (face_time)
					for (int i = 0; i < n_posted_faces; ++i) face_time[posted_faces[i]] += elapsed;
#endif
				n = 0;
			}

#if defined(USE_MPI) && MPI_TIMING_DETAIL
			double sync_start = MPI_Wtime();
#endif
			communicator->synchronize();
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			if (sync_wait_time) *sync_wait_time += MPI_Wtime() - sync_start;
#endif
		}
	};
	// --- X direction ---
	if (mbl.DimX && (neighborsBC[XMIN] == BC_COPY || neighborsBC[XMAX] == BC_COPY))
	{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
		dir_timer_start[0] = MPI_Wtime();
#endif
		dir_start[0] = n;
#ifdef EXPLICIT_ALLOC
#ifndef AWARE_MPI
		real_t *sxmin = h_mpiData.TransBufSend_xmin, *sxmax = h_mpiData.TransBufSend_xmax;
		real_t *rxmin = h_mpiData.TransBufRecv_xmin, *rxmax = h_mpiData.TransBufRecv_xmax;
#else
		real_t *sxmin = d_mpiData.TransBufSend_xmin, *sxmax = d_mpiData.TransBufSend_xmax;
		real_t *rxmin = d_mpiData.TransBufRecv_xmin, *rxmax = d_mpiData.TransBufRecv_xmax;
#endif
#else
		real_t *sxmin = h_mpiData->TransBufSend_xmin, *sxmax = h_mpiData->TransBufSend_xmax;
		real_t *rxmin = h_mpiData->TransBufRecv_xmin, *rxmax = h_mpiData->TransBufRecv_xmax;
#endif
#if MPI_PAIR_SERIAL_SCHEDULE
		auto post_x_face = [&](int face) {
			if (face == XMIN)
			{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
				face_start[XMIN] = n;
#endif
				reqs[n++] = communicator->Isend(sxmin, Ghost_CellSz_x, data_type, neighborsRank[X_MIN], 100);
				reqs[n++] = communicator->Irecv(rxmin, Ghost_CellSz_x, data_type, neighborsRank[X_MIN], 200);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
				face_count[XMIN] = n - face_start[XMIN];
				if (dir_bytes) dir_bytes[0] += static_cast<double>(Ghost_CellSz_x) * sizeof(real_t);
				if (face_bytes) face_bytes[XMIN] += static_cast<double>(Ghost_CellSz_x) * sizeof(real_t);
#endif
			}
			else if (face == XMAX)
			{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
				face_start[XMAX] = n;
#endif
				reqs[n++] = communicator->Irecv(rxmax, Ghost_CellSz_x, data_type, neighborsRank[X_MAX], 100);
				reqs[n++] = communicator->Isend(sxmax, Ghost_CellSz_x, data_type, neighborsRank[X_MAX], 200);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
				face_count[XMAX] = n - face_start[XMAX];
				if (dir_bytes) dir_bytes[0] += static_cast<double>(Ghost_CellSz_x) * sizeof(real_t);
				if (face_bytes) face_bytes[XMAX] += static_cast<double>(Ghost_CellSz_x) * sizeof(real_t);
#endif
			}
		};
		run_pair_serial_schedule(0, mx, mbl.myMpiPos_x, XMIN, XMAX, post_x_face);
#else
		if (neighborsBC[XMIN] == BC_COPY)
		{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			face_start[XMIN] = n;
#endif
			reqs[n++] = communicator->Isend(sxmin, Ghost_CellSz_x, data_type, neighborsRank[X_MIN], 100);
			reqs[n++] = communicator->Irecv(rxmin, Ghost_CellSz_x, data_type, neighborsRank[X_MIN], 200);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			face_count[XMIN] = n - face_start[XMIN];
			if (dir_bytes) dir_bytes[0] += static_cast<double>(Ghost_CellSz_x) * sizeof(real_t);
			if (face_bytes) face_bytes[XMIN] += static_cast<double>(Ghost_CellSz_x) * sizeof(real_t);
#endif
		}
		if (neighborsBC[XMAX] == BC_COPY)
		{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			face_start[XMAX] = n;
#endif
			reqs[n++] = communicator->Irecv(rxmax, Ghost_CellSz_x, data_type, neighborsRank[X_MAX], 100);
			reqs[n++] = communicator->Isend(sxmax, Ghost_CellSz_x, data_type, neighborsRank[X_MAX], 200);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			face_count[XMAX] = n - face_start[XMAX];
			if (dir_bytes) dir_bytes[0] += static_cast<double>(Ghost_CellSz_x) * sizeof(real_t);
			if (face_bytes) face_bytes[XMAX] += static_cast<double>(Ghost_CellSz_x) * sizeof(real_t);
#endif
		}
		dir_count[0] = n - dir_start[0];
#if MPI_DIR_SERIAL_TIMER
		if (dir_count[0] > 0)
		{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			wait_dir_and_record_faces(0, XMIN, XMAX);
#else
			MPI_Waitall(dir_count[0], reqs + dir_start[0], MPI_STATUSES_IGNORE);
#endif
			n = 0;
		}
#endif
#endif
	}

	// --- Y direction ---
	if (mbl.DimY && (neighborsBC[YMIN] == BC_COPY || neighborsBC[YMAX] == BC_COPY))
	{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
		dir_timer_start[1] = MPI_Wtime();
#endif
		dir_start[1] = n;
#ifdef EXPLICIT_ALLOC
#ifndef AWARE_MPI
		real_t *symin = h_mpiData.TransBufSend_ymin, *symax = h_mpiData.TransBufSend_ymax;
		real_t *rymin = h_mpiData.TransBufRecv_ymin, *rymax = h_mpiData.TransBufRecv_ymax;
#else
		real_t *symin = d_mpiData.TransBufSend_ymin, *symax = d_mpiData.TransBufSend_ymax;
		real_t *rymin = d_mpiData.TransBufRecv_ymin, *rymax = d_mpiData.TransBufRecv_ymax;
#endif
#else
		real_t *symin = h_mpiData->TransBufSend_ymin, *symax = h_mpiData->TransBufSend_ymax;
		real_t *rymin = h_mpiData->TransBufRecv_ymin, *rymax = h_mpiData->TransBufRecv_ymax;
#endif
#if MPI_PAIR_SERIAL_SCHEDULE
		auto post_y_face = [&](int face) {
			if (face == YMIN)
			{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
				face_start[YMIN] = n;
#endif
				reqs[n++] = communicator->Isend(symin, Ghost_CellSz_y, data_type, neighborsRank[Y_MIN], 300);
				reqs[n++] = communicator->Irecv(rymin, Ghost_CellSz_y, data_type, neighborsRank[Y_MIN], 400);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
				face_count[YMIN] = n - face_start[YMIN];
				if (dir_bytes) dir_bytes[1] += static_cast<double>(Ghost_CellSz_y) * sizeof(real_t);
				if (face_bytes) face_bytes[YMIN] += static_cast<double>(Ghost_CellSz_y) * sizeof(real_t);
#endif
			}
			else if (face == YMAX)
			{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
				face_start[YMAX] = n;
#endif
				reqs[n++] = communicator->Irecv(rymax, Ghost_CellSz_y, data_type, neighborsRank[Y_MAX], 300);
				reqs[n++] = communicator->Isend(symax, Ghost_CellSz_y, data_type, neighborsRank[Y_MAX], 400);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
				face_count[YMAX] = n - face_start[YMAX];
				if (dir_bytes) dir_bytes[1] += static_cast<double>(Ghost_CellSz_y) * sizeof(real_t);
				if (face_bytes) face_bytes[YMAX] += static_cast<double>(Ghost_CellSz_y) * sizeof(real_t);
#endif
			}
		};
		run_pair_serial_schedule(1, my, mbl.myMpiPos_y, YMIN, YMAX, post_y_face);
#else
		if (neighborsBC[YMIN] == BC_COPY)
		{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			face_start[YMIN] = n;
#endif
			reqs[n++] = communicator->Isend(symin, Ghost_CellSz_y, data_type, neighborsRank[Y_MIN], 300);
			reqs[n++] = communicator->Irecv(rymin, Ghost_CellSz_y, data_type, neighborsRank[Y_MIN], 400);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			face_count[YMIN] = n - face_start[YMIN];
			if (dir_bytes) dir_bytes[1] += static_cast<double>(Ghost_CellSz_y) * sizeof(real_t);
			if (face_bytes) face_bytes[YMIN] += static_cast<double>(Ghost_CellSz_y) * sizeof(real_t);
#endif
		}
		if (neighborsBC[YMAX] == BC_COPY)
		{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			face_start[YMAX] = n;
#endif
			reqs[n++] = communicator->Irecv(rymax, Ghost_CellSz_y, data_type, neighborsRank[Y_MAX], 300);
			reqs[n++] = communicator->Isend(symax, Ghost_CellSz_y, data_type, neighborsRank[Y_MAX], 400);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			face_count[YMAX] = n - face_start[YMAX];
			if (dir_bytes) dir_bytes[1] += static_cast<double>(Ghost_CellSz_y) * sizeof(real_t);
			if (face_bytes) face_bytes[YMAX] += static_cast<double>(Ghost_CellSz_y) * sizeof(real_t);
#endif
		}
		dir_count[1] = n - dir_start[1];
#if MPI_DIR_SERIAL_TIMER
		if (dir_count[1] > 0)
		{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			wait_dir_and_record_faces(1, YMIN, YMAX);
#else
			MPI_Waitall(dir_count[1], reqs + dir_start[1], MPI_STATUSES_IGNORE);
#endif
			n = 0;
		}
#endif
#endif
	}

	// --- Z direction ---
	if (mbl.DimZ && (neighborsBC[ZMIN] == BC_COPY || neighborsBC[ZMAX] == BC_COPY))
	{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
		dir_timer_start[2] = MPI_Wtime();
#endif
		dir_start[2] = n;
#ifdef EXPLICIT_ALLOC
#ifndef AWARE_MPI
		real_t *szmin = h_mpiData.TransBufSend_zmin, *szmax = h_mpiData.TransBufSend_zmax;
		real_t *rzmin = h_mpiData.TransBufRecv_zmin, *rzmax = h_mpiData.TransBufRecv_zmax;
#else
		real_t *szmin = d_mpiData.TransBufSend_zmin, *szmax = d_mpiData.TransBufSend_zmax;
		real_t *rzmin = d_mpiData.TransBufRecv_zmin, *rzmax = d_mpiData.TransBufRecv_zmax;
#endif
#else
		real_t *szmin = h_mpiData->TransBufSend_zmin, *szmax = h_mpiData->TransBufSend_zmax;
		real_t *rzmin = h_mpiData->TransBufRecv_zmin, *rzmax = h_mpiData->TransBufRecv_zmax;
#endif
#if MPI_PAIR_SERIAL_SCHEDULE
		auto post_z_face = [&](int face) {
			if (face == ZMIN)
			{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
				face_start[ZMIN] = n;
#endif
				reqs[n++] = communicator->Isend(szmin, Ghost_CellSz_z, data_type, neighborsRank[Z_MIN], 500);
				reqs[n++] = communicator->Irecv(rzmin, Ghost_CellSz_z, data_type, neighborsRank[Z_MIN], 600);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
				face_count[ZMIN] = n - face_start[ZMIN];
				if (dir_bytes) dir_bytes[2] += static_cast<double>(Ghost_CellSz_z) * sizeof(real_t);
				if (face_bytes) face_bytes[ZMIN] += static_cast<double>(Ghost_CellSz_z) * sizeof(real_t);
#endif
			}
			else if (face == ZMAX)
			{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
				face_start[ZMAX] = n;
#endif
				reqs[n++] = communicator->Irecv(rzmax, Ghost_CellSz_z, data_type, neighborsRank[Z_MAX], 500);
				reqs[n++] = communicator->Isend(szmax, Ghost_CellSz_z, data_type, neighborsRank[Z_MAX], 600);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
				face_count[ZMAX] = n - face_start[ZMAX];
				if (dir_bytes) dir_bytes[2] += static_cast<double>(Ghost_CellSz_z) * sizeof(real_t);
				if (face_bytes) face_bytes[ZMAX] += static_cast<double>(Ghost_CellSz_z) * sizeof(real_t);
#endif
			}
		};
		run_pair_serial_schedule(2, mz, mbl.myMpiPos_z, ZMIN, ZMAX, post_z_face);
#else
		if (neighborsBC[ZMIN] == BC_COPY)
		{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			face_start[ZMIN] = n;
#endif
			reqs[n++] = communicator->Isend(szmin, Ghost_CellSz_z, data_type, neighborsRank[Z_MIN], 500);
			reqs[n++] = communicator->Irecv(rzmin, Ghost_CellSz_z, data_type, neighborsRank[Z_MIN], 600);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			face_count[ZMIN] = n - face_start[ZMIN];
			if (dir_bytes) dir_bytes[2] += static_cast<double>(Ghost_CellSz_z) * sizeof(real_t);
			if (face_bytes) face_bytes[ZMIN] += static_cast<double>(Ghost_CellSz_z) * sizeof(real_t);
#endif
		}
		if (neighborsBC[ZMAX] == BC_COPY)
		{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			face_start[ZMAX] = n;
#endif
			reqs[n++] = communicator->Irecv(rzmax, Ghost_CellSz_z, data_type, neighborsRank[Z_MAX], 500);
			reqs[n++] = communicator->Isend(szmax, Ghost_CellSz_z, data_type, neighborsRank[Z_MAX], 600);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			face_count[ZMAX] = n - face_start[ZMAX];
			if (dir_bytes) dir_bytes[2] += static_cast<double>(Ghost_CellSz_z) * sizeof(real_t);
			if (face_bytes) face_bytes[ZMAX] += static_cast<double>(Ghost_CellSz_z) * sizeof(real_t);
#endif
		}
		dir_count[2] = n - dir_start[2];
#if MPI_DIR_SERIAL_TIMER
		if (dir_count[2] > 0)
		{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			wait_dir_and_record_faces(2, ZMIN, ZMAX);
#else
			MPI_Waitall(dir_count[2], reqs + dir_start[2], MPI_STATUSES_IGNORE);
#endif
			n = 0;
		}
#endif
#endif
	}

	// Wait for all non-blocking communications to complete
#if !MPI_DIR_SERIAL_TIMER
	for (int d = 0; d < 3; ++d)
	{
		if (dir_count[d] > 0)
		{
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			double t0 = MPI_Wtime();
#endif
			MPI_Waitall(dir_count[d], reqs + dir_start[d], MPI_STATUSES_IGNORE);
#if defined(USE_MPI) && MPI_TIMING_DETAIL
			if (dir_time) dir_time[d] += MPI_Wtime() - t0;
#endif
		}
	}
#endif

#if defined(USE_MPI) && MPI_TIMING_DETAIL
	double post_sync_start = MPI_Wtime();
#endif
	communicator->synchronize();
#if defined(USE_MPI) && MPI_TIMING_DETAIL
	if (post_sync_wait_time) *post_sync_wait_time += MPI_Wtime() - post_sync_start;
#endif

#ifdef EXPLICIT_ALLOC
// =======================================================
#ifndef AWARE_MPI
	MpiBufCpy(d_mpiData, h_mpiData, q);
#endif // end AWARE_MPI
// =======================================================
#else
	middle::MemCpy(d_mpiData, h_mpiData, sizeof(MpiData), q, middle::MemCpy_t::HtD);
#endif // end EXPLICIT_ALLOC

}

int MpiTrans::MpiAllReduce(int &var, int Option)
{
	int temp = var;
#ifdef USE_MPI
	communicator->allReduce(&var, &temp, 1, mpiUtils::MpiComm::INT, Option);
#endif // end USE_MPI
	var = temp;
	return temp;
}

real_t MpiTrans::MpiAllReduce(real_t &var, int Option)
{
	real_t temp = var;
#ifdef USE_MPI
	communicator->allReduce(&var, &temp, 1, data_type, Option);
#endif // end USE_MPI
	var = temp;
	return temp;
}

bool MpiTrans::BocastTrue(const bool mayTrue)
{
	int error_t = mayTrue ? 1 : 0;
#if defined(USE_MPI) && MPI_BOCAST_TRUE
	int error_any = 0;
	communicator->allReduce(&error_t, &error_any, 1, mpiUtils::MpiComm::INT, mpiUtils::MpiComm::MAX);
	error_t = error_any;
#endif // end USE_MPI
	return error_t != 0;
}
