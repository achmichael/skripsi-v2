import type { Capacity, FormSchema, SectionSchema } from "@/schemas/types";

// Exact values from core/config/config.py — the pipeline requires these strings
const CITIES = [
	"Bandung",
	"Banjarmasin",
	"Bantul",
	"Batam",
	"Bekasi",
	"Bogor",
	"Bojonegoro",
	"Cimahi",
	"Cirebon",
	"Denpasar",
	"Depok",
	"Gresik",
	"Jakarta Barat",
	"Jakarta Pusat",
	"Jakarta Selatan",
	"Jakarta Timur",
	"Jakarta Utara",
	"Jember",
	"Kediri",
	"Lamongan",
	"Madiun",
	"Makassar",
	"Malang",
	"Medan",
	"Mojokerto",
	"Palembang",
	"Pamekasan",
	"Pasuruan",
	"Pekanbaru",
	"Pontianak",
	"Probolinggo",
	"Purwokerto",
	"Semarang",
	"Sidoarjo",
	"Sleman",
	"Solo",
	"Surabaya",
	"Tangerang",
	"Tangerang Selatan",
	"Yogyakarta",
	"Lainnya",
];

const DAILY_USAGE = [
	"Tidak ada / tidak digunakan",
	"Jarang, kurang dari 2 jam per hari",
	"Sedang, sekitar 2-5 jam per hari",
	"Sering, sekitar 6-10 jam per hari",
	"Sangat sering, lebih dari 10 jam per hari",
];

const WEEKLY_USAGE = [
	"Tidak ada / tidak digunakan",
	"Jarang, 1-2 kali per minggu",
	"Sedang, 3-4 kali per minggu",
	"Sering, 5-6 kali per minggu",
	"Sangat sering, hampir setiap hari",
];

const KULKAS_SIZES = [
	"Tidak ada",
	"Kecil / 1 pintu",
	"Sedang / 2 pintu",
	"Besar / side by side",
	"Tidak tahu",
];

const AC_PK = [
	"Tidak ada AC",
	"1/2 PK",
	"3/4 PK",
	"1 PK",
	"1.5 PK",
	"2 PK atau lebih",
	"Tidak tahu",
];

// Exact values from core/config/config.py — required by the frequency/ordinal encoders
export const OTHER_DEVICE_TYPES = [
	"Pompa air",
	"Setrika",
	"Dispenser",
	"Komputer/Laptop",
	"Oven/Microwave",
	"Blender/Mixer",
	"Charger HP/perangkat kecil",
	"Lainnya",
] as const;

export const OTHER_DEVICE_USAGE = [
	"Jarang, 1-2 kali per minggu",
	"Sedang, 3-4 kali per minggu",
	"Sering, hampir setiap hari",
	"Sangat sering, setiap hari dan cukup lama",
] as const;

export function buildSchema(capacity: Capacity): FormSchema {
	const sections: SectionSchema[] = [
		{
			id: "profil",
			title: "Profil Rumah Tangga",
			description: "Informasi dasar tentang rumah dan lokasi Anda",
			fields: [
				{
					name: "kota",
					label: "Kota / Kabupaten",
					type: "select",
					required: true,
					help_text:
						"Lokasi rumah Anda. Mempengaruhi tarif pajak penerangan jalan (PBJT).",
					options: CITIES,
					section: "profil",
				},
				{
					name: "status_subsidi",
					label: "Status Subsidi Listrik",
					type: "select",
					required: true,
					options: ["Subsidi", "Non Subsidi"],
					help_text:
						"Apakah listrik Anda mendapat subsidi dari pemerintah? Pelanggan 900 VA umumnya bersubsidi.",
					section: "profil",
				},
			],
		},
		{
			id: "token",
			title: "Informasi Token",
			description: "Detail pembelian token listrik Anda",
			fields: [
				{
					name: "nominal_token",
					label: "Nominal Token",
					type: "number",
					unit: "Rp",
					min: 20000,
					max: 5000000,
					required: true,
					default_value: 100000,
					help_text:
						"Nilai token yang akan Anda beli (contoh: 50.000, 100.000, 200.000).",
					section: "token",
				},
			],
		},
		{
			id: "perangkat",
			title: "Perangkat Listrik",
			description: "Perangkat yang digunakan sehari-hari di rumah Anda",
			fields: [
				// Kulkas
				{
					name: "kulkas_jumlah",
					label: "Jumlah Kulkas",
					type: "number",
					unit: "unit",
					min: 0,
					max: 5,
					required: true,
					default_value: 1,
					section: "perangkat",
				},
				{
					name: "kulkas_kategori",
					label: "Ukuran Kulkas",
					type: "select",
					required: true,
					options: KULKAS_SIZES,
					default_value: "Kecil / 1 pintu",
					help_text: "Ukuran kulkas yang paling sering digunakan.",
					section: "perangkat",
					depends_on: { field: "kulkas_jumlah", not_value: "0" },
				},
				// TV
				{
					name: "tv_jumlah",
					label: "Jumlah TV",
					type: "number",
					unit: "unit",
					min: 0,
					max: 5,
					required: true,
					default_value: 1,
					section: "perangkat",
				},
				{
					name: "tv_kategori",
					label: "Penggunaan TV",
					type: "select",
					required: true,
					options: DAILY_USAGE,
					default_value: "Sedang, sekitar 2-5 jam per hari",
					help_text: "Rata-rata berapa lama TV menyala per hari.",
					section: "perangkat",
					depends_on: { field: "tv_jumlah", not_value: "0" },
				},
				// AC
				{
					name: "ac_jumlah",
					label: "Jumlah AC",
					type: "number",
					unit: "unit",
					min: 0,
					max: 5,
					required: true,
					default_value: 0,
					section: "perangkat",
				},
				{
					name: "ac_pk",
					label: "Kapasitas AC (PK)",
					type: "select",
					required: true,
					options: AC_PK,
					default_value: "Tidak ada AC",
					help_text:
						"Daya pendinginan AC Anda. PK (Paardekracht) menunjukkan kapasitas.",
					section: "perangkat",
					depends_on: { field: "ac_jumlah", not_value: "0" },
				},
				{
					name: "ac_kategori",
					label: "Penggunaan AC",
					type: "select",
					required: true,
					options: DAILY_USAGE,
					default_value: "Tidak ada / tidak digunakan",
					help_text: "Rata-rata berapa lama AC menyala per hari.",
					section: "perangkat",
					depends_on: { field: "ac_jumlah", not_value: "0" },
				},
				// Kipas
				{
					name: "kipas_jumlah",
					label: "Jumlah Kipas Angin",
					type: "number",
					unit: "unit",
					min: 0,
					max: 10,
					required: true,
					default_value: 2,
					section: "perangkat",
				},
				{
					name: "kipas_kategori",
					label: "Penggunaan Kipas",
					type: "select",
					required: true,
					options: DAILY_USAGE,
					default_value: "Sedang, sekitar 2-5 jam per hari",
					help_text: "Rata-rata berapa lama kipas menyala per hari.",
					section: "perangkat",
					depends_on: { field: "kipas_jumlah", not_value: "0" },
				},
				// Rice Cooker
				{
					name: "rice_cooker_jumlah",
					label: "Jumlah Rice Cooker",
					type: "number",
					unit: "unit",
					min: 0,
					max: 3,
					required: true,
					default_value: 1,
					section: "perangkat",
				},
				{
					name: "rice_cooker_kategori",
					label: "Penggunaan Rice Cooker",
					type: "select",
					required: true,
					options: DAILY_USAGE,
					default_value: "Sedang, sekitar 2-5 jam per hari",
					help_text: "Termasuk mode warm. Rata-rata pemakaian per hari.",
					section: "perangkat",
					depends_on: { field: "rice_cooker_jumlah", not_value: "0" },
				},
				// Mesin Cuci
				{
					name: "mesin_cuci_jumlah",
					label: "Jumlah Mesin Cuci",
					type: "number",
					unit: "unit",
					min: 0,
					max: 3,
					required: true,
					default_value: 1,
					section: "perangkat",
				},
				{
					name: "mesin_cuci_kategori",
					label: "Penggunaan Mesin Cuci",
					type: "select",
					required: true,
					options: WEEKLY_USAGE,
					default_value: "Sedang, 3-4 kali per minggu",
					help_text: "Berapa kali mesin cuci digunakan per minggu.",
					section: "perangkat",
					depends_on: { field: "mesin_cuci_jumlah", not_value: "0" },
				},
				// Peralatan lain (3 slot, sama seperti kolom Alat_Lain_1..3 pada dataset)
				...[1, 2, 3].flatMap((n) => [
					{
						name: `alat_lain_${n}_jumlah`,
						label: `Jumlah Peralatan Lain ${n}`,
						type: "number" as const,
						unit: "unit",
						min: 0,
						max: 3,
						required: true,
						default_value: 0,
						section: "perangkat",
					},
					{
						name: `alat_lain_${n}_jenis`,
						label: "Jenis Peralatan",
						type: "select" as const,
						required: true,
						options: [...OTHER_DEVICE_TYPES],
						default_value: "Pompa air",
						help_text: "Contoh: setrika, pompa air, dispenser, atau komputer.",
						section: "perangkat",
						depends_on: { field: `alat_lain_${n}_jumlah`, not_value: "0" },
					},
					{
						name: `alat_lain_${n}_kategori`,
						label: "Seberapa Sering Digunakan",
						type: "select" as const,
						required: true,
						options: [...OTHER_DEVICE_USAGE],
						default_value: "Sedang, 3-4 kali per minggu",
						help_text:
							"Rata-rata berapa kali peralatan ini dipakai dalam seminggu.",
						section: "perangkat",
						depends_on: { field: `alat_lain_${n}_jumlah`, not_value: "0" },
					},
				]),
			],
		},
	];

	return { capacity, sections };
}

export function getExampleData(
	capacity: Capacity,
): Record<string, string | number> {
	const base = {
		kota: "Surabaya",
		jumlah_anggota: 4,
		status_subsidi: capacity === "900" ? "Subsidi" : "Non Subsidi",
		nominal_token:
			capacity === "900" ? 50000 : capacity === "1300" ? 100000 : 200000,
		frekuensi_isi: 2,
		kulkas_jumlah: 1,
		kulkas_kategori: "Sedang / 2 pintu",
		tv_jumlah: 1,
		tv_kategori: "Sedang, sekitar 2-5 jam per hari",
		ac_jumlah: capacity === "900" ? 0 : 1,
		ac_pk: capacity === "900" ? "Tidak ada AC" : "1 PK",
		ac_kategori:
			capacity === "900"
				? "Tidak ada / tidak digunakan"
				: "Sedang, sekitar 2-5 jam per hari",
		kipas_jumlah: 2,
		kipas_kategori: "Sedang, sekitar 2-5 jam per hari",
		rice_cooker_jumlah: 1,
		rice_cooker_kategori: "Sedang, sekitar 2-5 jam per hari",
		mesin_cuci_jumlah: 1,
		mesin_cuci_kategori: "Sedang, 3-4 kali per minggu",
		alat_lain_1_jumlah: 1,
		alat_lain_1_jenis: "Setrika",
		alat_lain_1_kategori: "Sering, hampir setiap hari",
		alat_lain_2_jumlah: 0,
		alat_lain_2_jenis: "Pompa air",
		alat_lain_2_kategori: "Sedang, 3-4 kali per minggu",
		alat_lain_3_jumlah: 0,
		alat_lain_3_jenis: "Pompa air",
		alat_lain_3_kategori: "Sedang, 3-4 kali per minggu",
	};
	return base;
}
