#include "global_class.h"
#include "solver_Ini/Thermo_device.h"
#include "solver_Ini/Mixing_device.h"
#include "solver_Reaction/ProductionRates.h"

/**
 * @brief Zero-dimensional constant-pressure ignition test
 *
 * Runs a single-cell constant-pressure reactor using the CHEMEQ2 ODE solver.
 * Initial conditions (T, p, yi) come from the JSON settings file.
 * Results are written to OutputDir/0D-Detonation-*.dat in Tecplot format.
 *
 * Usage: ./ZeroDimReaction <settings.json>
 */
int main(int argc, char *argv[])
{
#ifdef USE_MPI
	MPI_Init(&argc, &argv);
#endif

	Setup setup(argc, argv);

	if (!setup.BlSz.RSources)
	{
		std::cerr << "Error: current MIXTURE_MODEL has no reactions. "
				  << "Rebuild with a reaction model, e.g.:\n"
				  << "  cmake .. -DMIXTURE_MODEL=Reaction/H2O_18_reaction\n";
		return 1;
	}

	// Read test parameters from JSON
	real_t p0 = ODETestRange[0], T0 = ODETestRange[1], equilibrium = ODETestRange[2];
	real_t t_end = ODETestRange[3], dt = ODETestRange[4], break_out = dt * ODETestRange[5];

	// y[0] = Temperature, y[1..NUM_SPECIES] = mass fractions
	const int _NL = NUM_SPECIES + 1;
	real_t y[_NL];
	y[0] = T0;
#ifdef ZeroMassFraction
	std::memcpy(y + 1, ZeroMassFraction.data(), NUM_SPECIES * sizeof(real_t));
#else
	std::memcpy(y + 1, setup.h_thermal.species_ratio_in, NUM_SPECIES * sizeof(real_t));
#endif

	real_t R = get_CopR(setup.h_thermal._Wi, y + 1);
	real_t rho = p0 / R / T0;

	// Output file
	std::filesystem::create_directories(OutputDir);
	std::string file_name = OutputDir + "/0D-Detonation-" + outputPrefix + "-" +
							std::to_string(int(T0)) + "K-" + std::to_string(int(p0)) + "Pa.dat";
	std::ofstream out(file_name);
	out << "variables= time(s),Temperature(K)";
	for (size_t n = 0; n < NUM_SPECIES; n++)
		out << ",xi_" << setup.species_name[n];
	for (size_t n = 0; n < NUM_SPECIES; n++)
		out << ",yi_" << setup.species_name[n];
	out << "\nzone t='0D-Detonation'\n";

	// Time integration loop
	real_t run_time = _DF(0.0), Temp;
	do
	{
		real_t xi[NUM_SPECIES];
		get_xi(xi, y + 1, setup.h_thermal._Wi, rho);
		out << run_time << " " << y[0];
		for (int n = 0; n < NUM_SPECIES; n++)
			out << " " << xi[n];
		for (int n = 0; n < NUM_SPECIES; n++)
			out << " " << y[n + 1];
		out << "\n";

		Temp = y[0];
		Chemeq2Cp<NUM_SPECIES, NUM_REA>(&setup.h_thermal, &setup.h_react, y, dt, rho, p0);
		run_time += dt;

		if (run_time > break_out)
			break;
	} while (std::fabs(Temp - y[0]) >= equilibrium || run_time < t_end);

	out.close();
	std::cout << "0D reaction test at " << T0 << "K, " << p0 << "Pa done.\n";

#ifdef USE_MPI
	MPI_Finalize();
#endif
	return 0;
}
