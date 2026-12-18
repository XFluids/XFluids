#include "../setupini.h"
#include "fworkdir.hpp"
#include <cstdlib>

namespace
{
const char *envValue(const char *name)
{
    const char *value = std::getenv(name);
    return (value && value[0] != '\0') ? value : "unset";
}

#ifdef USE_MPI
#if MPI_TOPOLOGY_DEVICE_MAP
const char *bcName(const BConditions bc)
{
    switch (bc)
    {
    case Inflow: return "Inflow";
    case Outflow: return "Outflow";
    case Symmetry: return "Symmetry";
    case Periodic: return "Periodic";
    case nslipWall: return "nslipWall";
    case viscWall: return "viscWall";
    case slipWall: return "slipWall";
    case innerBlock: return "innerBlock";
    case BC_COPY: return "BC_COPY";
    case BC_UNDEFINED: return "BC_UNDEFINED";
    default: return "UNKNOWN";
    }
}

void printMpiTopologyDeviceMap(const Setup &setup)
{
    MPI_Barrier(MPI_COMM_WORLD);
    if (setup.myRank == 0)
    {
        std::cout << "MPI topology/device map:\n"
                  << "    mpi grid = (" << setup.BlSz.mx << "," << setup.BlSz.my << "," << setup.BlSz.mz << ")\n"
                  << "    note: neighbors are ranks in MPI Cartesian communicator; device_id is the selected visible device index.\n"
                  << "    visible env: HIP_VISIBLE_DEVICES=" << envValue("HIP_VISIBLE_DEVICES")
                  << ", ROCR_VISIBLE_DEVICES=" << envValue("ROCR_VISIBLE_DEVICES")
                  << ", CUDA_VISIBLE_DEVICES=" << envValue("CUDA_VISIBLE_DEVICES") << "\n";
    }
    MPI_Barrier(MPI_COMM_WORLD);

    for (int r = 0; r < setup.nRanks; ++r)
    {
        if (setup.myRank == r)
        {
#if __VENDOR_SUBMIT__
            vendorDeviceProp prop;
            CheckGPUErrors(vendorGetDeviceProperties(&prop, setup.DeviceSelect[2]));
#endif
            std::cout << "    world_rank " << setup.myRank
                      << " local_rank " << setup.localRank << "/" << setup.localRanks
                      << " cart_rank " << setup.mpiTrans->myRank
                      << " coords=(" << setup.BlSz.myMpiPos_x
                      << "," << setup.BlSz.myMpiPos_y
                      << "," << setup.BlSz.myMpiPos_z << ")"
                      << " DeviceSelect=(" << setup.DeviceSelect[0]
                      << "," << setup.DeviceSelect[1]
                      << "," << setup.DeviceSelect[2] << ")";
#if __VENDOR_SUBMIT__
            std::cout << " PCI=(" << prop.pciDomainID
                      << ":" << prop.pciBusID
                      << ":" << prop.pciDeviceID << ")";
#endif
            std::cout << "\n"
                      << "        XMIN rank=" << setup.mpiTrans->neighborsRank[X_MIN]
                      << " bc=" << bcName(setup.mpiTrans->neighborsBC[X_MIN])
                      << ", XMAX rank=" << setup.mpiTrans->neighborsRank[X_MAX]
                      << " bc=" << bcName(setup.mpiTrans->neighborsBC[X_MAX]) << "\n"
                      << "        YMIN rank=" << setup.mpiTrans->neighborsRank[Y_MIN]
                      << " bc=" << bcName(setup.mpiTrans->neighborsBC[Y_MIN])
                      << ", YMAX rank=" << setup.mpiTrans->neighborsRank[Y_MAX]
                      << " bc=" << bcName(setup.mpiTrans->neighborsBC[Y_MAX]) << "\n"
                      << "        ZMIN rank=" << setup.mpiTrans->neighborsRank[Z_MIN]
                      << " bc=" << bcName(setup.mpiTrans->neighborsBC[Z_MIN])
                      << ", ZMAX rank=" << setup.mpiTrans->neighborsRank[Z_MAX]
                      << " bc=" << bcName(setup.mpiTrans->neighborsBC[Z_MAX]) << "\n";
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
    if (setup.myRank == 0)
        std::cout << "<---------------------------------------------------> \n";
    MPI_Barrier(MPI_COMM_WORLD);
}
#endif
#endif
}

// =======================================================
// // // struct Setup Member function definitions
// =======================================================
size_t Setup::adv_id = 0;
size_t Setup::sbm_id = 0;
bool Setup::adv_push = true;
std::vector<std::vector<Assign>> Setup::adv_nd;

Setup::Setup(int argc, char **argv, int rank, int nranks)
    : myRank(rank), nRanks(nranks), localRank(rank), localRanks(nranks), apa(argc, argv)
{
#ifdef USE_MPI // Create MPI session if MPI enabled
    MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
    MPI_Comm_size(MPI_COMM_WORLD, &nRanks);
#if defined(MPI_VERSION) && (MPI_VERSION >= 3)
    MPI_Comm localComm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &localComm);
    MPI_Comm_rank(localComm, &localRank);
    MPI_Comm_size(localComm, &localRanks);
    MPI_Comm_free(&localComm);
#else
    localRank = myRank;
    localRanks = nRanks;
#endif
#endif         // USE_MPI
    ReWrite(); // rewrite parameters using appended options
    // // sycl::queue construction
    if (DeviceSelect.size() < 3)
    {
        std::cerr << "Error: DeviceSelect requires three integers: count, platform_id, device_id.\n";
        exit(EXIT_FAILURE);
    }
    auto platforms = sycl::platform::get_platforms();
    if (DeviceSelect[1] < 0 || static_cast<size_t>(DeviceSelect[1]) >= platforms.size())
    {
        std::cerr << "Error: selected platform_id " << DeviceSelect[1]
                  << " is outside detected platform count " << platforms.size() << ".\n";
        exit(EXIT_FAILURE);
    }
    auto devices = platforms[DeviceSelect[1]].get_devices();
    if (DeviceSelect[2] < 0 || static_cast<size_t>(DeviceSelect[2]) >= devices.size())
    {
        std::cerr << "Error: selected device_id " << DeviceSelect[2]
                  << " is outside detected device count " << devices.size()
                  << " on platform " << DeviceSelect[1] << ".\n"
                  << "       world_rank=" << myRank << ", local_rank=" << localRank
                  << ", HIP_VISIBLE_DEVICES=" << envValue("HIP_VISIBLE_DEVICES")
                  << ", ROCR_VISIBLE_DEVICES=" << envValue("ROCR_VISIBLE_DEVICES")
                  << ", CUDA_VISIBLE_DEVICES=" << envValue("CUDA_VISIBLE_DEVICES") << "\n";
        exit(EXIT_FAILURE);
    }
#if defined(__ACPP_ENABLE_HIP_TARGET__) || defined(__ACPP_ENABLE_CUDA_TARGET__)
    CheckGPUErrors(vendorSetDevice(DeviceSelect[2]));
#endif
    q = sycl::queue(devices[DeviceSelect[2]]);
    // // get Work directory
    WorkDir = getWorkDir(std::string(argv[0]), "XFLUIDS");
    // // NOTE: read_grid
    grid = Gridread(q, BlSz, WorkDir + "/" + std::string(INI_SAMPLE), myRank, nRanks);

    // begin runtime read , fluid && compoent characteristics set
    // // TODO: XFluids read
    ReadSpecies();
    if (ReactSources)
    {
        ReadReactions();
    }

    // end runtime read

    // read && caculate coffes for visicity
    if (Visc)
        GetFitCoefficient();

    init(); // Ini
#ifdef USE_MPI
    mpiTrans = new MpiTrans(BlSz, Boundarys);
    mpiTrans->communicator->synchronize();
#if MPI_TOPOLOGY_DEVICE_MAP
    printMpiTopologyDeviceMap(*this);
#endif
#endif // end USE_MPI
    {
        //std::cout << "Selected Device: " << middle::DevInfo(q) << "  of rank: " << myRank << std::endl;
    }
#ifdef USE_MPI
    mpiTrans->communicator->synchronize();
    if (0 == myRank)
#endif // end USE_MPI
    {
#if __VENDOR_SUBMIT__
        vendorDeviceProp prop;
        CheckGPUErrors(vendorGetDeviceProperties(&prop, DeviceSelect[2]));
        // printf("  PCI Bus ID= %d; PCI Device ID= %d; PCI domain ID= %d; ECC= %d \n", prop.pciBusID, prop.pciDeviceID, prop.pciDomainID, prop.ECCEnabled);
        printf("  Global Memory size= %2.1f GB;  clock freqency= %d khz;\n", double(prop.totalGlobalMem >> 20) / 1024.0, prop.memoryClockRate / 1000);
        printf("  Warp Size= %d;", prop.warpSize);
        printf("  multiProcessorCount= %d \n", prop.multiProcessorCount);
        printf("  32bit register number per block= %d = 256 x %d\n", prop.regsPerBlock, prop.regsPerBlock / 256);
        printf("  L2 cache size= %d MB;", prop.l2CacheSize / 1024 / 1024);
        printf("  Shared Memory per block: %ld KB\n", prop.sharedMemPerBlock / 1024);
#if defined(__ACPP_ENABLE_HIP_TARGET__)
        printf("  maxThreadsPerMultiProcessor= %d;\n", prop.maxThreadsPerMultiProcessor);
#elif defined(__ACPP_ENABLE_CUDA_TARGET__)
        printf("  maxBlocksPerMultiProcessor= %d; maxThreadsPerMultiProcessor= %d= %d x %d;\n",
               prop.maxBlocksPerMultiProcessor, prop.maxThreadsPerMultiProcessor, prop.maxBlocksPerMultiProcessor, prop.maxThreadsPerMultiProcessor / prop.maxBlocksPerMultiProcessor);
#endif
        printf("  Max threads per block= %d;  Max Threads in 3D= %d x %d x %d;", prop.maxThreadsPerBlock, prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
        printf("  Max Grid Size : %d x %d x %d.\n", prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
#endif
        std::cout << "<---------------------------------------------------> \n";
        std::cout << "Setup_ini is copying buffers into Device . ";
    }

    CpyToGPU();
} // Setup::Setup end
