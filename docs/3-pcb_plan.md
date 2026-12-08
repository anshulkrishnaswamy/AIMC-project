# Room-temperature PCB crossbar plan (draft)

Status: plan only. Part numbers and values below are suggestions and are **unverified** (not checked against datasheets, stock or cryo behaviour). Verify before ordering.

## Goal
Build a small analog crossbar on a normal PCB, measure MVM error, noise and drift at room temperature with the protocol in `docs/measurement_format.md`, then take the same board (or a variant) to Onnes and measure it cold. The data should fit the same columns as `results/sweep.csv`.

**A standard PCB crossbar is not superconducting.** FR4, copper traces, resistors, potentiometers, op-amps and ADCs are ordinary conductors/semiconductors. Cooling it shows how conventional parts behave at low temperature (resistance, noise, device failure), not superconducting in-memory compute. A real superconducting array needs superconducting devices and wiring chosen with Onnes. Ask Onnes what they can cool and measure (temperature range, wiring, allowed parts) before designing the cold version.

## Stage A: fixed-weight crossbar (simplest, start here)
- Size: 4x4, then 8x8 (differential pair per weight means 2 devices per weight).
- Weights: precision thin-film resistors, values chosen from a seeded random W (log the seed). Use sockets or 0 ohm links so weights can be changed. Resistor tolerance sets programming noise (e.g. 0.1% to 1%, unverified).
- Drive: DAC or a few fixed voltage levels on rows; an analog mux to step through input vectors.
- Readout: one transimpedance op-amp per column, then an ADC (16 bit class, SPI) with multiplexed channels. Use differential columns, subtract in software.
- Measure: error vs size (4x4 vs 8x8), read noise (repeat reads), temperature dependence. No programmable drift at this stage.

## Stage B: programmable conductances (later)
- Option 1: digital potentiometers or switched resistor ladders per cell give programmable "bits". Check pot resistance tolerance and temperature coefficient.
- Option 2: real memristive / PCM devices if Onnes or a collaborator can supply them; this is where drift becomes measurable.
- Needs per-cell addressing, so the board grows in complexity; confirm Stage A works first.

## KiCad notes
- Project in `hardware/` (not created yet). Schematic sheets: crossbar matrix, row drivers, column TIA + ADC, power, connector.
- Use 4 layer board if possible: ground plane, short column traces, guard the TIA inputs. Keep rows and columns on separate layers to limit coupling.
- Add test points on every column, a reference resistor channel, and a temperature sensor footprint.
- Connector: a header that maps cleanly to the cryostat wiring (to be agreed with Onnes).

## Cooling at Onnes (open questions, all unverified)
- Which parts survive 77 K and 4 K? Many ICs and ceramic capacitors change behaviour; thin-film resistors usually drift less than carbon ones. Needs testing, ask Onnes for known-good parts.
- Op-amps and ADCs may need to stay warm, with only the crossbar cold. That changes wiring length and noise.
- Thermal cycling can crack solder joints and board; plan a few test cycles.
- Expected benefit to check: thermal (Johnson) noise falls with temperature, which the simulation models as sqrt(T/300). This is an assumption to test, not a result.

## Next steps
1. Confirm with Onnes: temperature range, wiring, size limit, which parts are allowed.
2. Fix Stage A array size and readout, pick parts, check datasheets.
3. Schematic in KiCad, review, order a small run.
