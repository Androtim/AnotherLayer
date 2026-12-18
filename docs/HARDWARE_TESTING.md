# How to Test AnotherLayer (No Coding Needed)

You do not need Rust, a compiler, or any coding tools to test AnotherLayer on your PC. Everything runs from two ready-to-use zip downloads in just a few minutes.

## 1. Download Both Archives

1. **AnotherLayer Build 2** (choose the Windows or Linux zip):
   [https://github.com/Androtim/AnotherLayer/releases/tag/build-2](https://github.com/Androtim/AnotherLayer/releases/tag/build-2)
2. **LayerBench v0.4.1** (automated 102-check stress & rendering suite):
   [https://github.com/Androtim/LayerBench/releases/tag/v0.4.1](https://github.com/Androtim/LayerBench/releases/tag/v0.4.1)

Unzip both downloads. For the smoothest setup, copy `LayerBench.exe` into the same folder as `al-run.exe` (or remember the folder path to `LayerBench.exe`).

## 2. Open a Terminal in the AnotherLayer Folder

- **Windows 10 / 11:** Open the extracted AnotherLayer folder in File Explorer, right-click an empty space inside the folder, and click **Open in Terminal**.
- **Linux:** Open your terminal and `cd` into the extracted AnotherLayer folder.

## 3. Run the Tests

### Step A: Quick System Check (~10 seconds)

Checks your GPU, Vulkan support, audio, and controller setup, then opens a short 300-frame live test window:

```powershell
.\al-run.exe --quick-test
```

*(On Linux, replace `.\al-run.exe` with `./al-run`.)*

### Step B: Automated 102-Check Benchmark (`LayerBench v0.4.1`)

Runs all 9 test suites and 102 checks automatically through AnotherLayer and writes a JSON report:

```powershell
.\al-run.exe --exec .\LayerBench.exe --guest-args "--auto"
```

*(If `LayerBench.exe` is in another folder, replace `.\LayerBench.exe` with its path, such as `..\LayerBench\LayerBench.exe`.)*

> **Important:** Do **not** use `--guest-args "--interactive"` when generating test reports. `--interactive` only opens the live 3D viewer to look around manually and **does NOT save report files**. Always use `--guest-args "--auto"` to save `reports/layerbench-report.json`.

### Step C (Optional): 30-Minute GPU Memory Soak

If you have 30 minutes to spare, you can run the full memory pressure and recovery check in addition to `--quick-test`:

```powershell
.\al-run.exe --full-test
```

## 4. Upload Your Report Files

All commands automatically save their results into a `reports/` folder inside your AnotherLayer directory. Upload or attach these exact files from `reports/`:

- `reports/hardware-report.md` (created by `--quick-test` or `--full-test`)
- `reports/demo-capture.png` (optional screenshot created by `--quick-test` or `--full-test`)
- `reports/layerbench-report.json` (created by `LayerBench.exe --guest-args "--auto"`)
- `reports/gpu-soak.json` (created if you ran `--full-test`)

## 5. Where to Share Results

- **GitHub:** Open a **[Hardware Verification Report](https://github.com/Androtim/AnotherLayer/issues/new?template=hardware_report.yml)** and paste or drag-and-drop your `reports/` files.
- **Fluxer:** Drop your files in the **[Fluxer Community](https://fluxer.gg/MMCYhEF7)** `#hardware-reports` / testing channel.

Include your preferred handle if you would like to be credited in `CREDITS.md`!
