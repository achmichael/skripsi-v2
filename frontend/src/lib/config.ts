export const API_BASE =
	import.meta.env.VITE_API_URL || "http://localhost:8000/api";
export const IS_MOCK = import.meta.env.VITE_MOCK_API === "false";
