# Heterogeneous Image Processing (OpenMP + OpenCL)

## Penyusun Proyek
- Nama  : Christofarel Rumana Putra
- NIM   : 25032014007
- Kelas : 2025A
- Prodi : Kecerdasan Artifisial
---

## Deskripsi Proyek

Proyek ini merupakan implementasi **Heterogeneous Computing** untuk pemrosesan citra dengan memanfaatkan kombinasi **CPU (OpenMP)** dan **GPU (OpenCL)**.

Sistem ini dirancang untuk mempercepat proses image processing dengan membagi beban komputasi berdasarkan karakteristik hardware:

- **OpenMP (CPU)** digunakan untuk:
  - Resize citra
  - Konversi grayscale

- **OpenCL (GPU)** digunakan untuk:
  - Gaussian blur (image filtering berbasis konvolusi)

Pipeline sistem juga diintegrasikan dengan Python sebagai pengatur alur data (orchestration).

### Fitur Utama
- Paralelisasi CPU menggunakan OpenMP
- Komputasi GPU menggunakan OpenCL
- Hybrid processing (CPU + GPU)
- Pipeline image processing otomatis dari input hingga output
- Perbandingan performa CPU vs Hybrid

---

## Cara Menjalankan Proyek

### 1. Persiapan Build
Pastikan sudah terinstall:
- CMake
- Compiler C++ (MSVC / MinGW)
- OpenMP support
- OpenCL SDK (Intel / NVIDIA / AMD)
- Python 3.x

---

### 2. Build Project (C++)

```bash
mkdir build
cd build
cmake -B build -S .. -G "Generator Name" -A x64 -DCMAKE_TOOLCHAIN_FILE="path/to/vcpkg.cmake"
cmake --build build
```

### 3. Cari file image_processing.---.pyd dari informasi terakhir build
Salin image_processing.---.pyd ke src/python
kemudian rename menjadi image_processing.pyd

### 4. Jalankan file python
```bash
python src/python/main.py
```

### 5. Buka folder output dan cek hasilnya


Link Youtube: https://youtu.be/irDvMsYjyPI
