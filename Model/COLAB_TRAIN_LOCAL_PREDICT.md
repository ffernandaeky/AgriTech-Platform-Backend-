# Workflow BERT: Training di Colab, Prediksi di Website Lokal

Workflow ini adalah mode yang direkomendasikan:

1. Google Colab A100 hanya dipakai untuk training model BERT.
2. Hasil training disimpan sebagai folder `indobert_output`.
3. Folder model dipindahkan ke `Backend/Model/indobert_output`.
4. Website lokal hanya menjalankan prediksi memakai model yang sudah tersimpan.

Dengan cara ini admin tidak perlu menjalankan Colab setiap kali memakai halaman AI Model.

## 1. Export Dataset dari Database Lokal

Pastikan PostgreSQL dan data `videos_labeled` sudah tersedia, lalu jalankan:

```powershell
cd "c:\Users\ekyfe\Documents\college\Tugas Akhir\PA_Youtube_Agriculture"
python Backend\Model\export_bert_training_data.py
```

Output file:

```text
Backend/Model/dataset_bert_for_colab.csv
```

File CSV ini yang akan diupload ke Google Colab dan dipakai oleh notebook `Model_BERT.ipynb`. Nama file boleh berbeda, karena notebook akan otomatis mencari CSV yang memiliki kolom `clean_text` dan `label_model`.

## 2. Training di Google Colab A100

Di Google Colab:

1. Pilih `Runtime` -> `Change runtime type`.
2. Set `Hardware accelerator` ke `GPU`.
3. Jika tersedia, pilih GPU `A100`.
4. Upload file dataset dan buka notebook training:
   - `Backend/Model/dataset_bert_for_colab.csv`
   - `Backend/Model/Model_BERT.ipynb`
5. Buka notebook tersebut di Google Colab, lalu jalankan semua cell dari atas ke bawah (`Runtime` -> `Run all`).

Default training memakai:

```text
EPOCH_LIST=[2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
BATCH_SIZE=16
MAX_LEN=256
LR=2e-5
BASE_MODEL=indobenchmark/indobert-base-p1
```

Jika ingin percobaan lebih cepat, ubah sementara `EPOCH_LIST` pada cell konfigurasi notebook, misalnya menjadi `[2, 4]`. Untuk hasil lengkap, gunakan daftar default.

Notebook akan memilih model terbaik berdasarkan `selection_score = (F1-score + Accuracy) / 2` pada data testing, lalu tetap menampilkan accuracy, precision, recall, F1-score, classification report, confusion matrix, dan tabel hasil lengkap untuk kebutuhan dokumentasi penelitian.

Setelah selesai, Colab akan membuat:

```text
indobert_output.zip
```

Download file zip tersebut. Di dalam zip, selain file model/tokenizer, notebook juga menyertakan:

```text
hasil_prediksi_bert_best_accuracy_f1.csv
hasil_prediksi_bert_best_all.csv
best_epoch_accuracy_f1_summary.csv
evaluation_predictions_best.csv
colab_training_summary.json
```

`hasil_prediksi_bert_best_accuracy_f1.csv` adalah dataset hasil klasifikasi BERT dari model epoch terbaik pada data `evaluation` 15%, lengkap dengan metadata `best_epoch`, `best_testing_accuracy`, dan `best_testing_f1_score`. File ini yang dipakai jika tabel database ingin berisi hasil penelitian dari best epoch.

`hasil_prediksi_bert_best_all.csv` adalah output opsional untuk seluruh dataset berlabel. Jumlah barisnya akan sama dengan data pelabelan, sehingga jangan dipakai sebagai hasil evaluasi penelitian final jika yang dibutuhkan adalah split evaluation 15%.

`best_epoch_accuracy_f1_summary.csv` berisi satu baris ringkasan metrik epoch terbaik untuk kebutuhan dokumentasi penelitian.

## 3. Pasang Model ke Project Lokal

Extract `indobert_output.zip`, lalu letakkan folder hasil extract di:

```text
Backend/Model/indobert_output
```

Isi folder minimal harus memiliki file seperti:

```text
config.json
model.safetensors
tokenizer.json
tokenizer_config.json
special_tokens_map.json
vocab.txt
hasil_prediksi_bert_best_accuracy_f1.csv
hasil_prediksi_bert_best_all.csv
best_epoch_accuracy_f1_summary.csv
```

Jika ingin langsung memasukkan CSV hasil prediksi epoch terbaik ke tabel `hasil_prediksi_bert`, jalankan:

```powershell
cd "c:\Users\ekyfe\Documents\college\Tugas Akhir\PA_Youtube_Agriculture"
python Backend\Model\import_bert_predictions_csv.py
```

Script tersebut membaca default CSV penelitian:

```text
Backend/Model/indobert_output/hasil_prediksi_bert_best_accuracy_f1.csv
```

Secara default script akan mengosongkan tabel `hasil_prediksi_bert` terlebih dahulu, supaya hasil lama dari prediksi website seluruh dataset tidak bercampur dengan hasil evaluation 15% dari best epoch.

Jika tidak ingin mengosongkan tabel, jalankan:

```powershell
$env:BERT_REPLACE_PREDICTIONS="0"
python Backend\Model\import_bert_predictions_csv.py
```

Jika lokasi CSV berbeda, set path manual:

```powershell
$env:BERT_PREDICTIONS_CSV="C:\path\to\hasil_prediksi_bert_best_accuracy_f1.csv"
python Backend\Model\import_bert_predictions_csv.py
```

Catatan penting:

- Tombol prediksi di website menjalankan model pada seluruh tabel `videos_labeled`, sehingga jumlah hasilnya akan sama dengan jumlah data pelabelan.
- Output penelitian dari Colab memakai split 70% training, 15% testing, dan 15% evaluation.
- Untuk laporan akhir dan database hasil penelitian best epoch, gunakan `hasil_prediksi_bert_best_accuracy_f1.csv`, bukan hasil prediksi website seluruh dataset.

## 4. Jalankan Backend dan Frontend Lokal

Backend:

```powershell
cd "c:\Users\ekyfe\Documents\college\Tugas Akhir\PA_Youtube_Agriculture"
$env:USE_COLAB_BERT="local"
python Backend\Main.py
```

Frontend:

```powershell
cd "c:\Users\ekyfe\Documents\college\Tugas Akhir\PA_Youtube_Agriculture\frontend"
npm run dev
```

Buka halaman admin `AI Model`, lalu klik:

```text
Jalankan Prediksi
```

Backend akan:

1. Membaca `Backend/Model/indobert_output/hasil_prediksi_bert_best_accuracy_f1.csv`.
2. Mengosongkan tabel `hasil_prediksi_bert`.
3. Mengisi tabel `hasil_prediksi_bert` dengan hasil evaluation 15% dari best epoch Colab.
4. Membaca research output dari `Backend/Model/indobert_output/colab_training_summary.json`.

Dengan alur ini, jumlah data di halaman AI Model mengikuti CSV best epoch, bukan seluruh tabel `videos_labeled`.

## 5. Kapan Perlu Training Ulang?

Training ulang hanya perlu dilakukan jika:

- Dataset bertambah banyak.
- Label/topik berubah.
- Akurasi model lama kurang bagus.
- Anda ingin mencoba epoch atau parameter baru.

Untuk penggunaan harian admin, cukup jalankan prediksi lokal dari website.
