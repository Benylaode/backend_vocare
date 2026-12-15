import os
import re
from datetime import date
from flask import Flask
from config import Config
from app import db
from app.model import User, Patient, RoleEnum

RESPONDENTS_BY_ROOM = {
    "PER PARU": [
        ("Yuyun", "Yuyun123"),
        ("Supiati", "Supiati123"),
        ("Tifa", "Tifa123"),
        ("Martha", "Martha123"),
        ("Nirwana", "Nirwana123"),
    ],
    "PER MAWAR": [
        ("Niar", "Niar123"),
        ("Sittichaula", "Chaula123"),
        ("Khairul", "Khairul123"),
        ("Jumarni", "Jumarni124"),
        ("Meiliana", "Liana123"),
    ],
    "PER INTERNA": [
        ("Christine", "Kris123"),
        ("Riska", "Riska123"),
        ("St marwa", "Marwa123"),
        ("Naomi", "Naomi123"),
        ("Nurrezkiani", "Rezki123"),
        ("Samsinar", "Sinar123"),
        ("Nurjannah", "Jannah123"),
        ("Fitri", "Fitri123"),
        ("Nurakmalunnisa", "Akmal123"),
        ("Rini", "Rini123"),
        ("Masdiana", "Diana123"),
        ("Nofa", "Nofa123"),
        ("Magfirah", "Fira123"),
    ],
    "PER VIP": [
        ("Asrianti", "Anti123"),
        ("Suriana", "Suriana123"),
        ("Nawia", "Wia123"),
        ("Nurulrahma", "Rahma123"),
        ("Hijriyah", "Ria123"),
        ("Sariani", "Sari123"),
        ("Hikma", "Unga123"),
        ("Suryaningsi", "Uya123"),
        ("Marwah", "Marwah123"),
        ("Ummul", "Ummul123"),
        ("Nurinda", "Inda123"),
    ],
    "PER BEDAH": [
        ("Asmara", "asmara123"),
        ("Akmal", "Akmal123"),
        ("Ervini", "Ervini123"),
        ("Anugrah", "Anugrah123"),
        ("Nurulhidayani", "Nurul123"),
        ("Diana", "Diana123"),
        ("Agustina", "Agustina123"),
        ("Alfrida", "Alfrida123"),
        ("Indaryani", "Indaryani123"),
        ("Yusnita", "Yus123"),
        ("Nurlina", "Lina123"),
        ("Rinayuliana", "Rina123"),
        ("Sudarmiati", "Sudarmiati123"),
    ],
}

SAMPLE_PATIENTS = [
    # PER PARU
    {"no_rekam_medis": "100101", "nama": "Ahmad Fauzi", "ruangan": "PER PARU", "tgl_lahir": date(1972, 4, 12), "jenis_kelamin": "L", "alamat": "Jl. Perintis Kemerdekaan No. 12", "agama": "Islam", "pekerjaan": "Wiraswasta", "status_perkawinan": "Menikah", "penanggung_jawab": "Siti Aminah", "hubungan_penanggung_jawab": "Istri", "kontak_penanggung_jawab": "081234560001"},
    {"no_rekam_medis": "100102", "nama": "Hendra Wijaya", "ruangan": "PER PARU", "tgl_lahir": date(1965, 9, 23), "jenis_kelamin": "L", "alamat": "Jl. Urip Sumoharjo No. 45", "agama": "Kristen", "pekerjaan": "Pensiunan", "status_perkawinan": "Menikah", "penanggung_jawab": "Maria Wijaya", "hubungan_penanggung_jawab": "Istri", "kontak_penanggung_jawab": "081234560002"},
    {"no_rekam_medis": "100103", "nama": "Rahmawati", "ruangan": "PER PARU", "tgl_lahir": date(1980, 1, 18), "jenis_kelamin": "P", "alamat": "Jl. Pettarani No. 8", "agama": "Islam", "pekerjaan": "Ibu Rumah Tangga", "status_perkawinan": "Menikah", "penanggung_jawab": "Basri", "hubungan_penanggung_jawab": "Suami", "kontak_penanggung_jawab": "081234560003"},
    # PER MAWAR
    {"no_rekam_medis": "100201", "nama": "Nurlaila Sari", "ruangan": "PER MAWAR", "tgl_lahir": date(1988, 6, 5), "jenis_kelamin": "P", "alamat": "Jl. Alauddin No. 19", "agama": "Islam", "pekerjaan": "Guru", "status_perkawinan": "Menikah", "penanggung_jawab": "Arifuddin", "hubungan_penanggung_jawab": "Suami", "kontak_penanggung_jawab": "081234560004"},
    {"no_rekam_medis": "100202", "nama": "Dewi Sartika", "ruangan": "PER MAWAR", "tgl_lahir": date(1993, 11, 2), "jenis_kelamin": "P", "alamat": "Jl. Hertasning No. 31", "agama": "Islam", "pekerjaan": "Karyawan Swasta", "status_perkawinan": "Belum Menikah", "penanggung_jawab": "Hasanuddin", "hubungan_penanggung_jawab": "Ayah", "kontak_penanggung_jawab": "081234560005"},
    {"no_rekam_medis": "100203", "nama": "Kartini Putri", "ruangan": "PER MAWAR", "tgl_lahir": date(1976, 3, 21), "jenis_kelamin": "P", "alamat": "Jl. Veteran Selatan No. 54", "agama": "Islam", "pekerjaan": "Pedagang", "status_perkawinan": "Menikah", "penanggung_jawab": "Syamsul", "hubungan_penanggung_jawab": "Suami", "kontak_penanggung_jawab": "081234560006"},
    # PER INTERNA
    {"no_rekam_medis": "100301", "nama": "Muh. Yusuf", "ruangan": "PER INTERNA", "tgl_lahir": date(1959, 7, 14), "jenis_kelamin": "L", "alamat": "Jl. Cendrawasih No. 22", "agama": "Islam", "pekerjaan": "Petani", "status_perkawinan": "Menikah", "penanggung_jawab": "Halimah", "hubungan_penanggung_jawab": "Istri", "kontak_penanggung_jawab": "081234560007"},
    {"no_rekam_medis": "100302", "nama": "Kasmawati", "ruangan": "PER INTERNA", "tgl_lahir": date(1970, 12, 9), "jenis_kelamin": "P", "alamat": "Jl. Ratulangi No. 10", "agama": "Islam", "pekerjaan": "ASN", "status_perkawinan": "Menikah", "penanggung_jawab": "Irwan", "hubungan_penanggung_jawab": "Suami", "kontak_penanggung_jawab": "081234560008"},
    {"no_rekam_medis": "100303", "nama": "Daniel Toding", "ruangan": "PER INTERNA", "tgl_lahir": date(1968, 5, 30), "jenis_kelamin": "L", "alamat": "Jl. Rappocini Raya No. 77", "agama": "Kristen", "pekerjaan": "Teknisi", "status_perkawinan": "Menikah", "penanggung_jawab": "Yohana", "hubungan_penanggung_jawab": "Istri", "kontak_penanggung_jawab": "081234560009"},
    # PER VIP
    {"no_rekam_medis": "100401", "nama": "Andi Makkasau", "ruangan": "PER VIP", "tgl_lahir": date(1963, 2, 17), "jenis_kelamin": "L", "alamat": "Jl. Penghibur No. 3", "agama": "Islam", "pekerjaan": "Pengusaha", "status_perkawinan": "Menikah", "penanggung_jawab": "Andi Tenri", "hubungan_penanggung_jawab": "Istri", "kontak_penanggung_jawab": "081234560010"},
    {"no_rekam_medis": "100402", "nama": "Hj. Maimunah", "ruangan": "PER VIP", "tgl_lahir": date(1955, 8, 8), "jenis_kelamin": "P", "alamat": "Jl. Sudirman No. 15", "agama": "Islam", "pekerjaan": "Pensiunan", "status_perkawinan": "Menikah", "penanggung_jawab": "Fajar", "hubungan_penanggung_jawab": "Anak", "kontak_penanggung_jawab": "081234560011"},
    {"no_rekam_medis": "100403", "nama": "Budi Santoso", "ruangan": "PER VIP", "tgl_lahir": date(1979, 10, 27), "jenis_kelamin": "L", "alamat": "Jl. Boulevard No. 9", "agama": "Katolik", "pekerjaan": "Manajer", "status_perkawinan": "Menikah", "penanggung_jawab": "Clara", "hubungan_penanggung_jawab": "Istri", "kontak_penanggung_jawab": "081234560012"},
    # PER BEDAH
    {"no_rekam_medis": "100501", "nama": "Rizky Ramadhan", "ruangan": "PER BEDAH", "tgl_lahir": date(1998, 1, 25), "jenis_kelamin": "L", "alamat": "Jl. Antang Raya No. 40", "agama": "Islam", "pekerjaan": "Mahasiswa", "status_perkawinan": "Belum Menikah", "penanggung_jawab": "Darwis", "hubungan_penanggung_jawab": "Ayah", "kontak_penanggung_jawab": "081234560013"},
    {"no_rekam_medis": "100502", "nama": "Suryadi", "ruangan": "PER BEDAH", "tgl_lahir": date(1984, 4, 3), "jenis_kelamin": "L", "alamat": "Jl. Daya No. 62", "agama": "Islam", "pekerjaan": "Supir", "status_perkawinan": "Menikah", "penanggung_jawab": "Ningsih", "hubungan_penanggung_jawab": "Istri", "kontak_penanggung_jawab": "081234560014"},
    {"no_rekam_medis": "100503", "nama": "Hasnah", "ruangan": "PER BEDAH", "tgl_lahir": date(1974, 9, 11), "jenis_kelamin": "P", "alamat": "Jl. Tamalanrea No. 28", "agama": "Islam", "pekerjaan": "Ibu Rumah Tangga", "status_perkawinan": "Menikah", "penanggung_jawab": "Ruslan", "hubungan_penanggung_jawab": "Suami", "kontak_penanggung_jawab": "081234560015"},
]


def make_email(username):
    """Build a unique, valid local email address from a username."""
    slug = re.sub(r"[^a-z0-9]+", ".", username.strip().lower()).strip(".")
    return f"{slug}@vocare.local"


def seed_database():
    """Create tables and seed admin, respondent users, rooms, and sample patients."""
    app = Flask(__name__)
    app.config.from_object(Config)
    db.init_app(app)
    with app.app_context():
        db.create_all()

        # 1. Seed Admin User
        admin_password = os.getenv("ADMIN_PASSWORD", "AdminVocare2026!")
        if not User.query.filter_by(username="admin").first():
            admin = User(
                username="admin",
                email="admin@vocare.local",
                role=RoleEnum.admin,
                ruangan=None,
            )
            admin.set_password(admin_password)
            db.session.add(admin)

        # 2. Seed Respondents by Room
        users_by_room = {}
        created_users = 0
        for room, members in RESPONDENTS_BY_ROOM.items():
            users_by_room[room] = []
            for username, password in members:
                user = User.query.filter_by(username=username).first()
                if not user:
                    user = User(
                        username=username,
                        email=make_email(username),
                        role=RoleEnum.user,
                        ruangan=room,
                    )
                    user.set_password(password)
                    db.session.add(user)
                    created_users += 1
                users_by_room[room].append(user)

        db.session.flush()

        # 3. Seed Sample Patients & Associate with Room Nurses
        created_patients = 0
        for pdata in SAMPLE_PATIENTS:
            patient = Patient.query.filter_by(no_rekam_medis=pdata["no_rekam_medis"]).first()
            if not patient:
                patient = Patient(**pdata, status_rawat="rawat_inap")
                db.session.add(patient)
                created_patients += 1
            for nurse in users_by_room.get(pdata["ruangan"], []):
                if nurse not in patient.users:
                    patient.users.append(nurse)

        db.session.commit()
        print(
            f"Seed complete: +{created_users} users, +{created_patients} patients "
            f"(total users={User.query.count()}, total patients={Patient.query.count()})."
        )


if __name__ == "__main__":
    seed_database()
