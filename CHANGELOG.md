# Changes

## 1.0.2 · 26 December 2026 · first public version

- The tool has a licence.
- The calculation is the same as in 1.0.1.

## 1.0.1 · 25 December 2026 · not published

- A click on a building now shows the building. Before, a building inside a zone could not be clicked, because the zones lay on top. This was found when the tool was used by hand in the ArcGIS Pro window.
- The sample data comes with a coloured layer, `San Francisco land use.lyrx`.
- The buildings are drawn when the map is closer than 1:15,000. Before, they came at 1:30,000 and hid the zones.
- A recorded height that is too low for the recorded floors is not used any more. The height then comes from the floors. One example is a hotel with 36 floors that was shown as 14 m high.

## 1.0.0 · 25 December 2026 · not published

First complete version.

- One input: a land use layer. The tool finds the field with the names by itself.
- Reads land use names in any language and leaves out uses without jobs.
- Draws the buildings from the newest open building map and measures heights in the newest satellite images with its own building model. It adds new buildings, uses the new height of buildings that grew, and leaves out buildings that are gone.
- Goes on working when a source does not answer: each one has a second source behind it.
- Estimates the jobs in every building, makes a heat map, and draws primary, secondary and specialised pressure zones.
- Two result layers, buildings and pressure zones, with a short report.
- Checked against counted jobs in San Francisco and Washington DC, against laser surveys in San Francisco and Phoenix, and against older images in Jeddah and Riyadh.
- Tried in Berlin, a city it had not seen, with German names. The known centres came out as the main zones.
