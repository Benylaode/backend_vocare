-- Vocare Database Initialization Script
-- Auto-executed by PostgreSQL on first container startup (/docker-entrypoint-initdb.d/)

DO $$ BEGIN
    CREATE TYPE roleenum AS ENUM ('admin', 'user', 'ketim');
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

DO $$ BEGIN
    CREATE TYPE status_rawat_enum AS ENUM ('rawat_inap', 'rawat_jalan', 'pulang', 'meninggal');
EXCEPTION WHEN duplicate_object THEN NULL;
END $$;

CREATE TABLE IF NOT EXISTS patients (
	id SERIAL NOT NULL, 
	no_rekam_medis VARCHAR(50), 
	ruangan VARCHAR(50), 
	nama VARCHAR(120) NOT NULL, 
	tgl_lahir DATE, 
	jenis_kelamin VARCHAR(10), 
	alamat TEXT, 
	agama VARCHAR(50), 
	pekerjaan VARCHAR(120), 
	status_perkawinan VARCHAR(50), 
	penanggung_jawab VARCHAR(120), 
	hubungan_penanggung_jawab VARCHAR(50), 
	kontak_penanggung_jawab VARCHAR(50), 
	status_rawat status_rawat_enum NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (no_rekam_medis)
);

CREATE TABLE IF NOT EXISTS users (
	id SERIAL NOT NULL, 
	username VARCHAR(50) NOT NULL, 
	role roleenum, 
	email VARCHAR(120) NOT NULL, 
	password_hash TEXT NOT NULL, 
	ruangan VARCHAR(50), 
	PRIMARY KEY (id), 
	UNIQUE (username), 
	UNIQUE (email)
);

CREATE TABLE IF NOT EXISTS assesments (
	id SERIAL NOT NULL, 
	tanggal TIMESTAMP WITHOUT TIME ZONE, 
	data JSON NOT NULL, 
	patient_id INTEGER, 
	user_id INTEGER, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id) ON DELETE SET NULL, 
	FOREIGN KEY(user_id) REFERENCES users (id)
);

CREATE TABLE IF NOT EXISTS intervensi (
	id SERIAL NOT NULL, 
	tanggal TIMESTAMP WITHOUT TIME ZONE, 
	implementasi TEXT, 
	evaluasi TEXT, 
	patient_id INTEGER NOT NULL, 
	user_id INTEGER, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id), 
	FOREIGN KEY(user_id) REFERENCES users (id)
);

CREATE TABLE IF NOT EXISTS patient_user (
	patient_id INTEGER NOT NULL, 
	user_id INTEGER NOT NULL, 
	PRIMARY KEY (patient_id, user_id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id), 
	FOREIGN KEY(user_id) REFERENCES users (id)
);

CREATE TABLE IF NOT EXISTS laporan (
	id SERIAL NOT NULL, 
	tanggal TIMESTAMP WITHOUT TIME ZONE, 
	subjective TEXT, 
	objective TEXT, 
	assessment TEXT, 
	plan TEXT, 
	"SDKI" TEXT, 
	"SIKI" TEXT, 
	"SLKI" TEXT, 
	tindakan_lanjutan TEXT, 
	keterangan TEXT, 
	dokter VARCHAR(120), 
	signature TEXT, 
	patient_id INTEGER NOT NULL, 
	user_id INTEGER, 
	assesment_id INTEGER, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id), 
	FOREIGN KEY(user_id) REFERENCES users (id), 
	FOREIGN KEY(assesment_id) REFERENCES assesments (id)
);

CREATE TABLE IF NOT EXISTS "CPPT" (
	id SERIAL NOT NULL, 
	tanggal TIMESTAMP WITHOUT TIME ZONE, 
	shift VARCHAR(20), 
	jabatan VARCHAR(120), 
	subjective TEXT, 
	objective TEXT, 
	assessment TEXT, 
	plan TEXT, 
	keterangan TEXT, 
	dokter VARCHAR(120), 
	signature TEXT, 
	patient_id INTEGER NOT NULL, 
	user_id INTEGER, 
	laporan_id INTEGER, 
	PRIMARY KEY (id), 
	FOREIGN KEY(patient_id) REFERENCES patients (id), 
	FOREIGN KEY(user_id) REFERENCES users (id), 
	FOREIGN KEY(laporan_id) REFERENCES laporan (id)
);

-- Seed Admin User
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('admin', 'admin', 'admin@vocare.local', 'scrypt:32768:8:1$IAkhKoaR27FjTvQW$a809c3a1dfbc8feb5e721f7fb664d697e4656ae3322e91239cdaf797526bb3707f71d93d9339f2ab86fc6c47397599fae209ecebf097d6a58bc958ff5adaf809', NULL) ON CONFLICT (username) DO NOTHING;

-- Seed Respondent Users by Room
-- PER PARU
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Yuyun', 'user', 'yuyun@vocare.local', 'scrypt:32768:8:1$lUQz9YT5s3RdJ6C7$cfd5602c6d478c59a95b640d8e1a1413aa9ebdf50b04846d3856e1f056e947e8cc8c441100260e358c307bc7f2d30eaecebecab5e10c73842684606e41390aff', 'PER PARU') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Supiati', 'user', 'supiati@vocare.local', 'scrypt:32768:8:1$jBG0FQnmUVFCEGJj$c3a90ad96f80e19b770bc16613d90e44c37e8f30da3029106888e89703f1abbf177aa72b582cf9bed67d8c7a725ac31b9c5e261dfc580bf590b6ef76ec1b7057', 'PER PARU') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Tifa', 'user', 'tifa@vocare.local', 'scrypt:32768:8:1$SRUqi9moHP6AB3FB$10f1c294371997cd26d4bebaf34a87ab7ef8d3c0ce25aefbae0ee8e768ff9cb31ccde37fb145d1a44148a9030f300eac20e8c567351379d189e54247a759c9f8', 'PER PARU') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Martha', 'user', 'martha@vocare.local', 'scrypt:32768:8:1$Bsa7B1aMMDSFv4mP$8937b138f07eca4d6528aeccdb5fdfe1bb02bcca938ddc78ba635075e41cfa2d2622aa4e355194890fd454bd7e234dcb8925ad7a645981094f647983d22ffcd5', 'PER PARU') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Nirwana', 'user', 'nirwana@vocare.local', 'scrypt:32768:8:1$1vd2GMg8jR1y4ChF$02be327ed4bfe5219150215763ff3675534619aee12be5280bad9b1d5b09e73ba1b02d8882faf9ec6538eecf64c6e4318a38dbc65c5e079d20f4c0c6bc174614', 'PER PARU') ON CONFLICT (username) DO NOTHING;
-- PER MAWAR
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Niar', 'user', 'niar@vocare.local', 'scrypt:32768:8:1$DQjqBn5Z7RuU6psi$f579f5e464832d2152b28f9c0371cf62254835ee5676508277382cf5e79ff39afd50d1c0b51623a4233c4eaece9ebff8b6c0b5649f87be3be8ad6144183b3b22', 'PER MAWAR') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Sittichaula', 'user', 'sittichaula@vocare.local', 'scrypt:32768:8:1$Kw9OLQNDNhdEVFLO$adcdb59c02a413019d7a36fe033a7d13e44081c64f6a270a984097cd4f59ea23d9e374ceb5162b12f072b4b2b7eeec3cbc38861328f9066835ac658bb884091a', 'PER MAWAR') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Khairul', 'user', 'khairul@vocare.local', 'scrypt:32768:8:1$KGDO4WB1gMu4R4DX$9c8a127d7e73a23cc13de9abcb3eb3c73fee8d30802958756ab87611ad6c4d66afc1f89aec8930d11bc824560af1f3a8a3fb3e8e4370b0af15faff16b93d8cb9', 'PER MAWAR') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Jumarni', 'user', 'jumarni@vocare.local', 'scrypt:32768:8:1$6iXIHySRRl2kCZmk$67e6c5d75a51fde51bcbe109e5e4fb9f4664b96326ffa642a86b303b51a28555f24de24624ad74046adda561b28c3dcf222be2121f9e987017fb4038f1a1f108', 'PER MAWAR') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Meiliana', 'user', 'meiliana@vocare.local', 'scrypt:32768:8:1$zaJM1zwLsPJSGk8C$e382fc7b35a50089aa0bf099c20779131c354ed96ffd545628314a47920fecda9e6088697afa4ef60bde7fec94345ca1f65b762512817dbf658d7b45d00840ed', 'PER MAWAR') ON CONFLICT (username) DO NOTHING;
-- PER INTERNA
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Christine', 'user', 'christine@vocare.local', 'scrypt:32768:8:1$vFXPJ0nBjV3b8OVE$5a2373fd06196f2c3f7145ee5fd347ea1088268ef04b8e28f016c3b79fff102a64980fb507de1689db6a5ada918fc494c172c4630462a4ba46bb5b2948be9808', 'PER INTERNA') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Riska', 'user', 'riska@vocare.local', 'scrypt:32768:8:1$Kh8UhJFRUBR1aA2b$3a4dc7ba1dcf206c8027b7f43cd478ce9602a864ef4d618e77536f63a3b02bf80a35164eb74d58916613c84fac0749d5954262570c8022d41da070786b6a38e9', 'PER INTERNA') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('St marwa', 'user', 'st.marwa@vocare.local', 'scrypt:32768:8:1$9ZrQXYtK7BSunZVP$da3ed12c86a34585161d611ab7def55e15ede1c109d31cc445f3923d6c1b7d86416803bba472fa854f3566ed223d61d0f67be7c2f1ae97c42c7d863762025e5a', 'PER INTERNA') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Naomi', 'user', 'naomi@vocare.local', 'scrypt:32768:8:1$WE9KvBz7qP67NoKd$cc10b365d136705208838b7542cf7a09940b91dfa3dc583b6b777502e4d8f2b7e3304b577388dab18777114098b50a4d21a93cc10f624e5233c24bd2dfad4b58', 'PER INTERNA') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Nurrezkiani', 'user', 'nurrezkiani@vocare.local', 'scrypt:32768:8:1$ArYFsdYXtXdgeMoz$02503f57c842f52ed6a5ecbf8a839f23c47d5db176c5006e6f327c1715d12dbac2f2af58f0f3e1716710b6d6db67fe5639eee776c1ebf1ac13b2bc01c9d27f95', 'PER INTERNA') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Samsinar', 'user', 'samsinar@vocare.local', 'scrypt:32768:8:1$R1dRDB7ML5dNBDnB$867ed8e1534e1fd657bc45e3bdcc1ac2d64da572ddc35b27db375efad18ab7b84c4aae43e377fd6abe731703dda67114696eb1f8581826decdd8fc08fd4dd541', 'PER INTERNA') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Nurjannah', 'user', 'nurjannah@vocare.local', 'scrypt:32768:8:1$sDnm4ab0XZEJb6zG$85f6f3f72101247665578c1abac7d5ecba9e0a0ebfefd369d078e486899a261b92caa49f0ddfd4250ae8c894020c17a0e96d164de1a962d60152b3b3800a2d83', 'PER INTERNA') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Fitri', 'user', 'fitri@vocare.local', 'scrypt:32768:8:1$wt0FIupdCCNLs4nP$b783b50074019e8032aab2ed209c0670d85db87bf65ee481551e1894875f13d615ae265efc8ab066cfeca148ec0e93930aa1007ddd84ba1a178bd4ccd42c9ea4', 'PER INTERNA') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Nurakmalunnisa', 'user', 'nurakmalunnisa@vocare.local', 'scrypt:32768:8:1$r9pIsOo3S5aPsalP$146edc7c505804478cf74eea4524450995abe32ec6a0fcb65972d71b15c8fea329dfd7b4ae8e39de00dca46895d4b337342529de880991189ba077357b0f21db', 'PER INTERNA') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Rini', 'user', 'rini@vocare.local', 'scrypt:32768:8:1$SLAM2QNP6ZUekEO2$e3d50acbfa22a972e5c44f3afa09b5647641bd9d5c2e50159115bf65726cde8af62b5c8a2c10668d64122cd6f7467353a9fa8265429b37f00256f30d3ce952a5', 'PER INTERNA') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Masdiana', 'user', 'masdiana@vocare.local', 'scrypt:32768:8:1$jZAzkKhgh91hsO4N$bfc4e3c51690ded7dbaaa9bc9113b97bb1525c20deedf867104ac42b75d47d78c5acb4e0642ae3fd804eda79cf26540a03db8f2a6cd6ed36ba997336d9e787f7', 'PER INTERNA') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Nofa', 'user', 'nofa@vocare.local', 'scrypt:32768:8:1$yO6LdNSxKeL2b341$cd45a759f7658884ba370e5dac6ddda25cf6126c0bb9e0284b878f67838bc1c4cfa3116cbfa3f14812727f368fc06708d3b3503b667fe77c42f0217e8ace0041', 'PER INTERNA') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Magfirah', 'user', 'magfirah@vocare.local', 'scrypt:32768:8:1$gHGv64ZIlt7IKcKO$a76b6161a9ec5b5d8f724915450861d11263773343610412aef12cb013a3b35c4f4ca370ecdedf4a1c7c11b0c8e01877feadb16617fcf9cd68b139a6c046bf19', 'PER INTERNA') ON CONFLICT (username) DO NOTHING;
-- PER VIP
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Asrianti', 'user', 'asrianti@vocare.local', 'scrypt:32768:8:1$skrYps5QIg7oLNoI$4ce7488ad5a398c87649aed00ddbec3161d97aa267e73986ab24a0268faae0e8fb060e1f10c594d8a1836953949296597f341cbf03526d7c07e9239c128d9f2b', 'PER VIP') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Suriana', 'user', 'suriana@vocare.local', 'scrypt:32768:8:1$ucjI1MJ4R1p7tAq7$76d2671fa28a77151cf4f862ba3dfdc98db3b5b2df940096035102dda3d2ac0d467cfe443e9bddbd18bf2f9bfe4def4bf8d76f4401de07f979073e820dc76d5f', 'PER VIP') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Nawia', 'user', 'nawia@vocare.local', 'scrypt:32768:8:1$EiZrNayFgvgo1igV$22fafc5a33972a096d05bd84ba6fb54f24851e6c9f08377054fa23f2b65187326dc268bcfde1af6ae94629ec50fc5e9016ca0c8efb63de4d294a6a5f41d580fd', 'PER VIP') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Nurulrahma', 'user', 'nurulrahma@vocare.local', 'scrypt:32768:8:1$fdUmrIZ8mUEBMVjc$2e0795cf341de9dcf937729d6febeedd0b8b40634756a03774daa27a6aa036b8ca44b94b72264d7923abab182f5b42533c3b6aa24c6a331567dd42bcdd4c9196', 'PER VIP') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Hijriyah', 'user', 'hijriyah@vocare.local', 'scrypt:32768:8:1$io8g8wRfNRfdHBd8$438fcf3d188f0818ae485cd75610c53849dcfabe500cee780a133619fbb4ff0078512d36dd5f6950ba60575f3514b66c9511903b6da13c0f33d4119bb125d39e', 'PER VIP') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Sariani', 'user', 'sariani@vocare.local', 'scrypt:32768:8:1$GTt2TAmgpCYExWDN$656627398a09adbfc8a07eb78eccbce111d9e547dc1dc1dcb9682ae7c180b3d9d544e6296723796a3ab7837a4668478d4e0b8f504b8d5b39f8f78794b583cd2c', 'PER VIP') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Hikma', 'user', 'hikma@vocare.local', 'scrypt:32768:8:1$HtvTQVP9hwiyONqG$670030f13ebb6042f913abbc712314a35504595a409f7288e3a697030103ceb8afd1fe14099456c74337645fdc5d6ed963892b67d168a99384352667ba671d4f', 'PER VIP') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Suryaningsi', 'user', 'suryaningsi@vocare.local', 'scrypt:32768:8:1$fGuplgaKttCqeN7o$e55c2253b16b54d021979abd63e337d8cc0edd9625fa1688ebd98fbc437bc4bb0212b18c1add1a831409d8cc781b21a4648a162e57f165af72f1d0cc1c9cd292', 'PER VIP') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Marwah', 'user', 'marwah@vocare.local', 'scrypt:32768:8:1$6LGrSKsW9i0Dcn4a$08ec5169c398623d3ac8292281f9ce84369df896ec3b6e2c5007660c9808caa0d5019a76447d7f5a09fec70f9852e073646e4024a52c594936018edc49b60975', 'PER VIP') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Ummul', 'user', 'ummul@vocare.local', 'scrypt:32768:8:1$MNE1IB8KaJE8bGN8$d61718766a1519552fccf900d32ba1496d7163a65befb97a7362b70b97b719354a3ab7dff759f2455a5837a903ddb834f93959aba7cec84433b953fe4f5b9e2b', 'PER VIP') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Nurinda', 'user', 'nurinda@vocare.local', 'scrypt:32768:8:1$5wkw5b0OiyLBQOLD$4a6b95c77c9ed1574191136b921fa998ee918f59e188951094331dac107e53b00bdc2d7691c3fce5edc431ff00c365263e160b6cd6bd8ccf236f54f8e35d0452', 'PER VIP') ON CONFLICT (username) DO NOTHING;
-- PER BEDAH
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Asmara', 'user', 'asmara@vocare.local', 'scrypt:32768:8:1$MbOEeuq1cFksqxEp$c1c461c13efc53e858f8521ffcf4523805af1b3ae355b14bf6282768a62d3f3654f13cc4dcc2286d6c52862e53416c5b5240f8e828d14b045dfc7221e2799cfd', 'PER BEDAH') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Akmal', 'user', 'akmal@vocare.local', 'scrypt:32768:8:1$c6aULkH88psvMBVr$2ab3de5d27a67923c9645f39363fd2ba40cae208f42e35234de552d68376195bfe71c34e5dfba7c03c0a94cf454ad9e64cad7ff2870b433951458f34633cb265', 'PER BEDAH') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Ervini', 'user', 'ervini@vocare.local', 'scrypt:32768:8:1$y6AMscgwGHWAq5KI$e6f2219a6650dcc152e643b90a6792a74dec3fc40ef3467b78207234ff69b095dbfd975c821e6663f3128c58f0080579e2e5b3d7e80432e10ce92c0e53aa6297', 'PER BEDAH') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Anugrah', 'user', 'anugrah@vocare.local', 'scrypt:32768:8:1$I7lT7ug2NJZCsoci$2de8a2071e2aa566b599302a16d024eda909137142a6a30d77d546186b72bb7fb7c7e07507c02fba955ec64c5f96319c0b6c091217ad8ef7c106fd303289157e', 'PER BEDAH') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Nurulhidayani', 'user', 'nurulhidayani@vocare.local', 'scrypt:32768:8:1$ME67DJdoqob7gNup$396d7f6c9b4428c6b6ddab092109e7aff84b159f7eb2cf07d5260ab3da00f661de2f574523c54cb2b0aeb816cbe9703fe4b6a694300149531ed204f23c3f6dfe', 'PER BEDAH') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Diana', 'user', 'diana@vocare.local', 'scrypt:32768:8:1$YXmRdOuBmJtsAGu3$8fb988e5f7b5dc14c0a9c5cc4cdf851b55941851a13cda3d0c97815471f88e91a3aa8555a1a459258d41e06ae92ccae4aafc06d21686c0e8e4904d5ae2bfbb18', 'PER BEDAH') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Agustina', 'user', 'agustina@vocare.local', 'scrypt:32768:8:1$YKS9KRfQPNWvCYon$896bd971d8cfdd6f782c6444fa60b65c69ef9981c66441e4eadfcf9cb8912356d710d3fb87b3722fddb4147e6d267c6e9420e99e51786727cb5a127cf2a7e459', 'PER BEDAH') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Alfrida', 'user', 'alfrida@vocare.local', 'scrypt:32768:8:1$vuYx2KEPGjzYOV31$f84e785735f482352bcb675d4052ed0594ac46d52394b77db2b728dfd3a0132bd1944a7410e0e63c0a1ffdec7fa696e108ea5881f809c6dc7a5c2295afa24698', 'PER BEDAH') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Indaryani', 'user', 'indaryani@vocare.local', 'scrypt:32768:8:1$xbPeXv7ABmyUD2KS$ba7c9b0782579fde2efb7f3e38fb71def004ae67922d6e860d770d1e2f334851d53f753e1af5e35e55a7b34005dfd910d4105e4969e77561c503ee83661a1bbc', 'PER BEDAH') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Yusnita', 'user', 'yusnita@vocare.local', 'scrypt:32768:8:1$kfvydm5hwfJQ5CL1$f94e6172d86506a15ba1fc7c2c8dc52c94bfbca4ee14b945da79774b5a11b5d0ae2d0291855a1709d0fe96d600887b4502ea063a059efcc6e67e1c262879c81f', 'PER BEDAH') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Nurlina', 'user', 'nurlina@vocare.local', 'scrypt:32768:8:1$kPEqtVOr4QTnKurx$1399e894136886c4e15f09f8e9f8319d7e346cea67025021d1ef95016685f7ba2d371875e87fd2ac93fc9d23c4d47b5192ca06a1d367125888a2d1979dc46a84', 'PER BEDAH') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Rinayuliana', 'user', 'rinayuliana@vocare.local', 'scrypt:32768:8:1$03EYfw8tEdbZnaxr$0d8fc6ed01ec68453bedb6da1e4c6ab9983109521db1ec1930661317e6db2a08127f7985f2fb402fc18e9fa58d764a309ad603179b11a3e953c26d10a0e48bad', 'PER BEDAH') ON CONFLICT (username) DO NOTHING;
INSERT INTO users (username, role, email, password_hash, ruangan) VALUES ('Sudarmiati', 'user', 'sudarmiati@vocare.local', 'scrypt:32768:8:1$XkLrOoGWMgPjp2Ie$dc3b6a1f1dc315d0632cffbc3979e911f52a154d7611ea071881574c3249f790fb9b74b1624c3a3a5710f7b6a780962a9f8416fb95cf0c7cd9befbf469a79ee5', 'PER BEDAH') ON CONFLICT (username) DO NOTHING;

-- Seed Sample Patients
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100101', 'PER PARU', 'Ahmad Fauzi', '1972-04-12', 'L', 'Jl. Perintis Kemerdekaan No. 12', 'Islam', 'Wiraswasta', 'Menikah', 'Siti Aminah', 'Istri', '081234560001', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100102', 'PER PARU', 'Hendra Wijaya', '1965-09-23', 'L', 'Jl. Urip Sumoharjo No. 45', 'Kristen', 'Pensiunan', 'Menikah', 'Maria Wijaya', 'Istri', '081234560002', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100103', 'PER PARU', 'Rahmawati', '1980-01-18', 'P', 'Jl. Pettarani No. 8', 'Islam', 'Ibu Rumah Tangga', 'Menikah', 'Basri', 'Suami', '081234560003', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100201', 'PER MAWAR', 'Nurlaila Sari', '1988-06-05', 'P', 'Jl. Alauddin No. 19', 'Islam', 'Guru', 'Menikah', 'Arifuddin', 'Suami', '081234560004', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100202', 'PER MAWAR', 'Dewi Sartika', '1993-11-02', 'P', 'Jl. Hertasning No. 31', 'Islam', 'Karyawan Swasta', 'Belum Menikah', 'Hasanuddin', 'Ayah', '081234560005', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100203', 'PER MAWAR', 'Kartini Putri', '1976-03-21', 'P', 'Jl. Veteran Selatan No. 54', 'Islam', 'Pedagang', 'Menikah', 'Syamsul', 'Suami', '081234560006', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100301', 'PER INTERNA', 'Muh. Yusuf', '1959-07-14', 'L', 'Jl. Cendrawasih No. 22', 'Islam', 'Petani', 'Menikah', 'Halimah', 'Istri', '081234560007', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100302', 'PER INTERNA', 'Kasmawati', '1970-12-09', 'P', 'Jl. Ratulangi No. 10', 'Islam', 'ASN', 'Menikah', 'Irwan', 'Suami', '081234560008', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100303', 'PER INTERNA', 'Daniel Toding', '1968-05-30', 'L', 'Jl. Rappocini Raya No. 77', 'Kristen', 'Teknisi', 'Menikah', 'Yohana', 'Istri', '081234560009', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100401', 'PER VIP', 'Andi Makkasau', '1963-02-17', 'L', 'Jl. Penghibur No. 3', 'Islam', 'Pengusaha', 'Menikah', 'Andi Tenri', 'Istri', '081234560010', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100402', 'PER VIP', 'Hj. Maimunah', '1955-08-08', 'P', 'Jl. Sudirman No. 15', 'Islam', 'Pensiunan', 'Menikah', 'Fajar', 'Anak', '081234560011', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100403', 'PER VIP', 'Budi Santoso', '1979-10-27', 'L', 'Jl. Boulevard No. 9', 'Katolik', 'Manajer', 'Menikah', 'Clara', 'Istri', '081234560012', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100501', 'PER BEDAH', 'Rizky Ramadhan', '1998-01-25', 'L', 'Jl. Antang Raya No. 40', 'Islam', 'Mahasiswa', 'Belum Menikah', 'Darwis', 'Ayah', '081234560013', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100502', 'PER BEDAH', 'Suryadi', '1984-04-03', 'L', 'Jl. Daya No. 62', 'Islam', 'Supir', 'Menikah', 'Ningsih', 'Istri', '081234560014', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;
INSERT INTO patients (no_rekam_medis, ruangan, nama, tgl_lahir, jenis_kelamin, alamat, agama, pekerjaan, status_perkawinan, penanggung_jawab, hubungan_penanggung_jawab, kontak_penanggung_jawab, status_rawat) VALUES ('100503', 'PER BEDAH', 'Hasnah', '1974-09-11', 'P', 'Jl. Tamalanrea No. 28', 'Islam', 'Ibu Rumah Tangga', 'Menikah', 'Ruslan', 'Suami', '081234560015', 'rawat_inap') ON CONFLICT (no_rekam_medis) DO NOTHING;

-- Link Room Nurses to Room Patients
INSERT INTO patient_user (patient_id, user_id) SELECT p.id, u.id FROM patients p JOIN users u ON u.ruangan = p.ruangan AND u.role = 'user' ON CONFLICT DO NOTHING;
