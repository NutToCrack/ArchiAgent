# archi-printer

Sends a sliced job to the printer standing in the architect's own room, over the local interface that printer
already runs: Moonraker (Klipper, so most Creality and Voron machines), PrusaLink, or OctoPrint in front of
anything else.

Three rules the code keeps:

- **Upload and start are separate calls.** A file on the printer costs nothing; a print that starts while
  nobody is in the room can ruin a bed or a night. So uploading never starts anything, and starting is its own
  decision, made out loud.
- **It reports the printer's own words.** State, temperatures, progress and the running file come back as the
  machine stated them, with the firmware that said so named.
- **It goes to the address the architect configured, and nowhere else.** Nothing is sent anywhere but that
  printer, and nothing but the G-code and its file name goes with it.
