from zoneinfo import ZoneInfo
from flask import Blueprint, request, jsonify
from app.model import db, Assesment, Patient, User
from flask_jwt_extended import jwt_required, get_jwt_identity
import faiss
import numpy as np
import os
from datetime import datetime
from app.utils import get_openai_client, get_ai_model, create_chat_completion, get_embedding_model_name
from sentence_transformers import SentenceTransformer
import pickle
import re
import json
from sqlalchemy import or_

client = get_openai_client()
api_model = get_ai_model()

model = SentenceTransformer(get_embedding_model_name())

assesment_bp = Blueprint("assesment_bp", __name__, url_prefix="/assesments")

FAISS_INDEX = None
EMBEDDING_DIM = 384
FAISS_INDEX_FILE = "app/faisses/assesment/assesmen.faiss"
PICKLE_FILE = "app/faisses/assesment/assesmen.pkl"

# === Utility Functions ===

def extract_medical_record_number(text):
    """Mencari nomor rekam medis (6-12 digit) dari text."""
    match = re.search(r"\b(\d{6,12})\b", text)
    return match.group(1) if match else None

def query_contains_rm_keyword(text):
    """Mengecek apakah query mengandung kata kunci RM."""
    keywords = ["nomor rekam medis", "no rekam medis", "no rm", "norm", "no. rm", "no.rm", "rm", "rekam medis"]
    return any(kw in text.lower() for kw in keywords)


def _flatten_to_text(value):
    """Convert nested dict/list values from LLM into clean readable Indonesian text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        parts = []
        for k, v in value.items():
            flat_v = _flatten_to_text(v)
            if not flat_v:
                continue
            label = str(k).replace("_", " ").strip().capitalize()
            parts.append(f"{label}: {flat_v}")
        return "; ".join(parts)
    if isinstance(value, list):
        parts = [_flatten_to_text(item) for item in value]
        return ", ".join(p for p in parts if p)
    return str(value).strip()


def sanitize_assessment_data(parsed_data):
    """Ensure all Flutter-displayed leaf fields are clean strings (no raw {key: val} maps)."""
    if not isinstance(parsed_data, dict):
        return parsed_data

    root = parsed_data.get("asesmen_awal_keperawatan")
    target = root if isinstance(root, dict) else parsed_data

    section_keys = {
        "informasi_umum",
        "kunjungan",
        "tanda_vital",
        "pemeriksaan_fisik",
        "asesmen_nyeri",
        "skrining_gizi",
        "skrining_risiko_jatuh",
        "status_psikososial",
        "rencana_perawatan",
        "administrasi",
        "edukasi",
        "riwayat_kesehatan",
    }

    for key, val in list(target.items()):
        key_lower = str(key).lower()
        if key_lower in section_keys and isinstance(val, dict):
            cleaned_section = {}
            for sub_k, sub_v in val.items():
                if key_lower == "pemeriksaan_fisik" and str(sub_k).lower() == "tanda_vital" and isinstance(sub_v, dict):
                    cleaned_section[sub_k] = {tv_k: _flatten_to_text(tv_v) for tv_k, tv_v in sub_v.items()}
                else:
                    cleaned_section[sub_k] = _flatten_to_text(sub_v)
            target[key] = cleaned_section
        elif key_lower == "masalah_keperawatan":
            if isinstance(val, list):
                target[key] = [_flatten_to_text(item) for item in val if _flatten_to_text(item)]
            elif isinstance(val, dict):
                target[key] = [f"{str(k).replace('_', ' ').capitalize()}: {_flatten_to_text(v)}" for k, v in val.items() if _flatten_to_text(v)]
            elif val is not None:
                text = _flatten_to_text(val)
                target[key] = [text] if text else []
        elif key_lower in {"keluhan_utama", "alergi", "rencana_asuhan_keperawatan"}:
            if isinstance(val, (dict, list)):
                target[key] = _flatten_to_text(val)

    return parsed_data

def initialize_faiss_index():
    global FAISS_INDEX
    if FAISS_INDEX is None:
        if os.path.exists(FAISS_INDEX_FILE):
            FAISS_INDEX = faiss.read_index(FAISS_INDEX_FILE)
        else:
            FAISS_INDEX = faiss.IndexIDMap(faiss.IndexFlatL2(EMBEDDING_DIM))
    return FAISS_INDEX

def save_faiss_index():
    if FAISS_INDEX is not None:
        faiss.write_index(FAISS_INDEX, FAISS_INDEX_FILE)

def load_mapping():
    if os.path.exists(PICKLE_FILE):
        with open(PICKLE_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def delete_from_faiss(assesment_id):
    """Menghapus ID dari FAISS index dan Mapping Pickle"""
    global FAISS_INDEX
    index = initialize_faiss_index()
    mapping = load_mapping()

    # Hapus dari Index FAISS
    try:
        index.remove_ids(np.array([assesment_id], dtype=np.int64))
        save_faiss_index()
    except Exception as e:
        print(f"Warning: Failed to remove ID {assesment_id} from FAISS: {e}")

    # Hapus dari Mapping Pickle
    if assesment_id in mapping:
        del mapping[assesment_id]
        with open(PICKLE_FILE, "wb") as f:
            pickle.dump(mapping, f)


# === CRUD ENDPOINTS ===

# 1. READ ALL (GET)
@assesment_bp.route("/", methods=["GET"])
@jwt_required()
def get_assesments():
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)

    # Gunakan outerjoin agar assesment tanpa pasien (standalone) tetap muncul
    query = Assesment.query.outerjoin(Patient)

    if user.role.name != 'admin' and user.ruangan:
        # Filter: Assesment di ruangan user ATAU Assesment yang dibuat user itu sendiri
        query = query.filter(
            or_(
                Patient.ruangan == user.ruangan,
                Assesment.user_id == user.id
            )
        )

    assesments = query.order_by(Assesment.tanggal.desc()).all()
    
    data = []
    for a in assesments:
        konten_data = a.data
        if isinstance(konten_data, str):
            try:
                konten_data = json.loads(konten_data)
            except:
                pass 
        konten_data = sanitize_assessment_data(konten_data)

        data.append({
            "id": a.id,
            "tanggal": a.tanggal.isoformat(),
            "perawat": a.user.username if a.user else (a.perawat if hasattr(a, 'perawat') else "Unknown"),
            "data": konten_data,
            "patient_id": a.patient_id,  # ← PASTI ADA (None / int)
            "patient_rm": a.patient.no_rekam_medis if a.patient else "Draft / Belum Ditentukan"
        })

    return jsonify({"status": 200, "message": "Success", "data": data}), 200


# 2. READ ONE (GET)
@assesment_bp.route("/<int:assesment_id>", methods=["GET"])
@jwt_required()
def get_assesment(assesment_id):
    assesment = Assesment.query.get(assesment_id)
    if not assesment:
        return jsonify({"status": 404, "message": "Assesment not found"}), 404
    
    konten = assesment.data
    if isinstance(konten, str):
        try:
            konten = re.sub(r"^```json\s*|\s*```$", "", konten.strip(), flags=re.DOTALL)
            konten = json.loads(konten)
        except Exception:
            pass
    konten = sanitize_assessment_data(konten)

    data = {
        "id": assesment.id,
        "tanggal": assesment.tanggal.isoformat(),
        "perawat": assesment.user.username if assesment.user else "Unknown",
        "data": konten,
        "patient_id": assesment.patient_id,
        "patient_rm": assesment.patient.no_rekam_medis if assesment.patient else None
    }
    return jsonify({"status": 200, "message": "Success", "data": data}), 200


# 3. CREATE (POST)
@assesment_bp.route("/", methods=["POST"])
@jwt_required()  
def create_assesment():
    user_id = int(get_jwt_identity())
    user = User.query.get(user_id)
    
    payload = request.get_json()
    
    if not payload or not payload.get("query"):
        return jsonify({"status": 400, "message": "Field required: query"}), 400

    query = payload["query"]
    perawat_name = user.username 
    
    # Patient ID Opsional (Standalone mode)
    patient_id = payload.get("patient_id")
    
    rm_in_query = extract_medical_record_number(query)
    keyword_found = query_contains_rm_keyword(query)
    patient = None

    # Validasi jika patient_id disertakan
    if patient_id:
        if not keyword_found and not rm_in_query:
             return jsonify({
                "status": 400,
                "message": "Query harus mencantumkan nomor rekam medis pasien jika ingin mengaitkan data secara langsung."
            }), 400

        patient = Patient.query.get(patient_id)
        if not patient:
            return jsonify({"status": 404, "message": "Pasien tidak ditemukan"}), 404

        if user.role.name != 'admin' and user.ruangan and patient.ruangan != user.ruangan:
             return jsonify({"status": 403, "message": f"Akses Ditolak. Pasien di ruangan {patient.ruangan}."}), 403
    
    # RAG: Search context
    query_vector = model.encode([query], convert_to_numpy=True).astype("float32")
    index = initialize_faiss_index()
    mapping = load_mapping()

    retrieved_data = []
    try:
        if index.ntotal > 0:
            k = min(3, index.ntotal)
            D, I = index.search(query_vector, k)
            for idx in I[0]:
                if idx != -1 and idx in mapping:
                    retrieved_data.append(mapping[idx])
    except Exception as e:
        return jsonify({"status": 500, "message": f"FAISS retrieval failed: {str(e)}"}), 500

    context = "\n".join(retrieved_data) if retrieved_data else "Tidak ada data relevan yang ditemukan."
    rm_info = rm_in_query if rm_in_query else (patient.no_rekam_medis if patient else "Belum Ditentukan")
    
    # AI Generation
    try:
        prompt = f"""
Berdasarkan data historis asesmen sebelumnya:
{context}

Susun JSON terstruktur untuk ASESMEN AWAL KEPERAWATAN RAWAT INAP dalam Bahasa Indonesia medis yang baku, akurat, dan rapi.
Nomor rekam medis pasien: {rm_info}
Transkrip / Query baru pasien:
{query}

ATURAN WAJIB (JANGAN DILANGGAR):
1. Kembalikan HANYA JSON valid (tanpa teks tambahan di luar JSON).
2. Root key WAJIB: "asesmen_awal_keperawatan".
3. SEMUA nilai field di dalam informasi_umum, kunjungan, tanda_vital, pemeriksaan_fisik, asesmen_nyeri, skrining_gizi, skrining_risiko_jatuh, status_psikososial, keluhan_utama, alergi, dan rencana_perawatan WAJIB berupa STRING TUNGGAL (teks biasa).
4. DILARANG KERAS membuat nested object {{...}} di dalam field pemeriksaan_fisik seperti thorak_dan_payudara, jantung, abdomen, kepala, mata, tht, mulut, leher, urogenital, ekstremitas, atau integumen. Gabungkan hasil inspeksi/palpasi/perkusi/auskultasi menjadi satu kalimat teks biasa yang rapi (contoh: "Inspeksi simetris, palpasi fremitus taktil normal, perkusi sonor, auskultasi bunyi napas vesikuler tanpa ronki/wheezing").
5. Gunakan istilah medis Bahasa Indonesia yang benar (misal: "perkusi sonor", "tidak ada nyeri tekan"). Jangan mengarang istilah aneh. Jika data tidak disebutkan dalam transkrip, isi "-".

STRUKTUR JSON WAJIB:
{{
  "asesmen_awal_keperawatan": {{
    "informasi_umum": {{
      "nomor_rekam_medis": "{rm_info}",
      "nama_lengkap": "...",
      "jenis_kelamin": "...",
      "tanggal_lahir": "...",
      "alamat": "...",
      "pekerjaan": "...",
      "status_perkawinan": "...",
      "penanggung_jawab": "...",
      "pendamping": "...",
      "kontak_penanggung_jawab": "..."
    }},
    "kunjungan": {{
      "tanggal_masuk": "...",
      "waktu_masuk": "...",
      "poliklinik_tujuan": "...",
      "cara_masuk": "..."
    }},
    "keluhan_utama": "...",
    "alergi": "...",
    "tanda_vital": {{
      "tekanan_darah": "...",
      "denyut_nadi": "...",
      "laju_pernapasan": "...",
      "suhu_tubuh_c": "..."
    }},
    "pemeriksaan_fisik": {{
      "kesadaran": "...",
      "kepala": "...",
      "mata": "...",
      "tht": "...",
      "mulut": "...",
      "leher": "...",
      "thorak_dan_payudara": "...",
      "jantung": "...",
      "abdomen": "...",
      "urogenital": "...",
      "ekstremitas": "...",
      "integumen": "..."
    }},
    "asesmen_nyeri": {{
      "sifat": "...",
      "lokasi": "...",
      "pencetus": "...",
      "penghilang": "...",
      "skala": "..."
    }},
    "skrining_gizi": {{
      "skor": "...",
      "tinggi_badan": "...",
      "berat_badan": "...",
      "IMT": "...",
      "penurunan_berat_badan": "...",
      "status_gizi": "..."
    }},
    "skrining_risiko_jatuh": {{
      "skor": "...",
      "kategori": "...",
      "alat_bantu_jalan": "..."
    }},
    "status_psikososial": {{
      "bahasa": "...",
      "komunikasi_dan_interaksi": "...",
      "status_emosional": "...",
      "kebutuhan_ibadah": "...",
      "pemahaman": "..."
    }},
    "masalah_keperawatan": ["..."],
    "rencana_perawatan": {{
      "rencana_asuhan_keperawatan": "..."
    }}
  }}
}}
"""

        completion = create_chat_completion(
            temperature=0.1,
            messages=[
                {
                    "role": "system",
                    "content": "Anda adalah perawat klinis senior yang menyusun data asesmen awal keperawatan dalam JSON valid dengan Bahasa Indonesia medis yang baku. Semua nilai pemeriksaan fisik harus berupa string tunggal, bukan nested object.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        ai_resp = completion.choices[0].message.content
        ai_json = re.sub(r"<\｜begin▁of▁sentence｜>", "", ai_resp).strip()
        ai_json = re.sub(r"^```json\s*|\s*```$", "", ai_json, flags=re.MULTILINE).strip()
        try:
            parsed_data = json.loads(ai_json)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", ai_json, flags=re.DOTALL)
            if not match:
                raise
            parsed_data = json.loads(match.group(0))
        parsed_data = sanitize_assessment_data(parsed_data)

    except Exception as e:
        parsed_data = {"error": str(e), "raw_response": ai_json if 'ai_json' in locals() else ""}
        return jsonify({"status": 500, "message": f"AI processing failed: {str(e)}"}), 500

    # Simpan ke DB
    new_assesment = Assesment()
    new_assesment.patient_id = patient.id if patient else None
    new_assesment.user_id = user.id
    new_assesment.tanggal = datetime.now(ZoneInfo("Asia/Makassar")).date()
    new_assesment.data = parsed_data
    db.session.add(new_assesment)
    db.session.commit()

    # Update FAISS jika ada pasien (agar relevan untuk pencarian masa depan)
    if patient:
        try:
            summary_text = f"RM:{patient.no_rekam_medis} | {query}"
            new_id = new_assesment.id 
            index.add_with_ids(query_vector, np.array([new_id]).astype('int64'))
            save_faiss_index()
            mapping[new_id] = summary_text
            with open(PICKLE_FILE, "wb") as f:
                pickle.dump(mapping, f)
        except Exception:
            pass

    return jsonify({
        "status": 201,
        "message": "Assesment created successfully",
        "data": {
            "id": new_assesment.id,
            "patient_id": new_assesment.patient_id,
            "data": parsed_data,
        },
    }), 201


# 4. UPDATE (PUT) - NEW!
@assesment_bp.route("/<int:assesment_id>", methods=["PUT"])
@jwt_required()
def update_assesment(assesment_id):
    """
    Update data asesmen (hasil JSON) atau menautkan ke pasien (patient_id).
    """
    assesment = Assesment.query.get(assesment_id)
    if not assesment:
        return jsonify({"status": 404, "message": "Assesment not found"}), 404

    data = request.get_json()
    if not data:
        return jsonify({"status": 400, "message": "No data provided"}), 400

    # A. Update Data JSON (Manual Correction dari Frontend)
    if "data" in data:
        assesment.data = data["data"]

    # B. Update/Link Patient ID
    if "patient_id" in data:
        new_patient_id = data["patient_id"]
        # Jika user mengirim null, berarti unlink
        if new_patient_id is None:
            assesment.patient_id = None
        else:
            # Validasi pasien ada
            patient = Patient.query.get(new_patient_id)
            if not patient:
                 return jsonify({"status": 404, "message": "Patient ID not found"}), 404
            assesment.patient_id = new_patient_id

    try:
        db.session.commit()
        return jsonify({"status": 200, "message": "Assesment updated successfully"}), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({"status": 500, "message": f"Database Error: {str(e)}"}), 500


# 5. DELETE (DELETE) - NEW!
@assesment_bp.route("/<int:assesment_id>", methods=["DELETE"])
@jwt_required()
def delete_assesment(assesment_id):
    """
    Hapus asesmen dari Database DAN dari Index FAISS (agar tidak muncul di RAG lagi).
    """
    assesment = Assesment.query.get(assesment_id)
    if not assesment:
        return jsonify({"status": 404, "message": "Assesment not found"}), 404

    try:
        # 1. Hapus dari Database
        db.session.delete(assesment)
        db.session.commit()

        # 2. Hapus dari FAISS (Pembersihan Data)
        delete_from_faiss(assesment_id)

        return jsonify({"status": 200, "message": "Assesment deleted successfully"}), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({"status": 500, "message": f"Delete Failed: {str(e)}"}), 500


# === SEARCH & QUESTIONS ===

@assesment_bp.route("/search", methods=["POST"])
@jwt_required()
def search_assesments():
    payload = request.get_json()
    query_string = payload.get("query") if payload else None

    if not query_string:
        return jsonify({"status": 400, "message": "Missing field: query"}), 400

    index = initialize_faiss_index()
    mapping = load_mapping()

    if index.ntotal == 0:
        return jsonify({"status": 200, "message": "No assessments in index", "data": []}), 200

    query_vector = model.encode([query_string], convert_to_numpy=True).astype("float32")
    k = 10
    distances, indices = index.search(query_vector, k)

    results = []
    for i, assesment_id in enumerate(indices[0]):
        if assesment_id in mapping:
            results.append({
                "id": int(assesment_id),
                "text_chunk": mapping[assesment_id],
                "relevance_score": float(1 / (1 + distances[0][i])),
            })

    return jsonify({"status": 200, "message": "Success", "data": results}), 200


@assesment_bp.route("/questions", methods=["GET"])
@jwt_required()
def get_assesmen_questions():
    # GENERAL FIELDS FIXED (Hardcoded sesuai permintaan sebelumnya)
    FIXED_GENERAL_FIELDS = [
        "Berapa nomor rekam medis pasien?",
        "Siapa nama lengkap pasien?",
        "Apa jenis kelamin pasien?",
        "Kapan tanggal lahir pasien?",
        "Apa status perkawinan pasien?",
        "Dimana alamat pasien?",
        "Apa pekerjaan pasien?",
        "Siapa nama penanggung jawab pasien?",
        "Apa hubungan penanggung jawab dengan pasien?",
        "Bagaimana kontak penanggung jawab?",
        "Tanggal/Jam berapa pasien tiba?",
        "Cara masuk (Jalan/Kursi Roda/Brankar)?",
        "Pasien masuk ke poliklinik mana?",
        "Apakah pasien datang dengan rujukan?",
        "Siapa pendamping pasien saat datang?",
        "Kelas pelayanan apa yang digunakan?",
        "Apa sumber data anamnesa?",
        "Keluhan yang dirasakan pasien?"
    ]

    if not os.path.exists(FAISS_INDEX_FILE) or not os.path.exists(PICKLE_FILE):
        return jsonify({
            "status": 200,
            "message": "Belum ada data historis.",
            "data": {
                "general_fields": FIXED_GENERAL_FIELDS,
                "pasien": [],
                "perawat": []
            }
        }), 200

    mapping = load_mapping()
    all_chunks = list(mapping.values())

    if not all_chunks:
        return jsonify({
            "status": 200, 
            "message": "Data historis kosong", 
            "data": {"general_fields": FIXED_GENERAL_FIELDS, "pasien": [], "perawat": []}
        }), 200

    context_text = "\n".join(all_chunks[-20:])

    try:
        prompt = f"""
        Analisis konteks data klinis historis berikut:
        {context_text}

        Tugas: Buat daftar pertanyaan asesmen keperawatan berbasis RAG.
        Output WAJIB berupa JSON dengan 2 key utama (general_fields sudah ada, tidak perlu dibuat):
        1. "pasien" → ARRAY berisi TEPAT 10 pertanyaan wawancara pasien.
        2. "perawat" → ARRAY berisi TEPAT 10 instruksi observasi/pemeriksaan fisik.
        """

        completion = create_chat_completion(
            messages=[{"role": "user", "content": prompt}]
        )

        ai_resp = completion.choices[0].message.content
        ai_json = re.sub(r"^```(?:json)?|```$", "", ai_resp.strip(), flags=re.MULTILINE)
        parsed_questions = json.loads(ai_json)

        # Safety check
        if "pasien" not in parsed_questions: parsed_questions["pasien"] = []
        if "perawat" not in parsed_questions: parsed_questions["perawat"] = []

        return jsonify({
            "status": 200,
            "message": "Daftar pertanyaan berhasil dibuat",
            "data": {
                "general_fields": FIXED_GENERAL_FIELDS,
                "pasien": parsed_questions["pasien"],
                "perawat": parsed_questions["perawat"]
            }
        }), 200

    except Exception as e:
        return jsonify({"status": 500, "message": f"AI Error: {str(e)}"}), 500