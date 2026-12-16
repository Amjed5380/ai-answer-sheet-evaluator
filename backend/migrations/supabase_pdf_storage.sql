-- =============================================================================
-- Supabase Storage ('answer-sheets') Policies & PostgreSQL URL Migration
-- Reuses the existing public 'answer-sheets' bucket (do NOT create new buckets).
-- =============================================================================

-- 1. Storage RLS Policies on existing 'answer-sheets' bucket
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'storage' AND tablename = 'objects'
          AND policyname = 'Allow authenticated uploads'
    ) THEN
        CREATE POLICY "Allow authenticated uploads"
        ON storage.objects FOR INSERT
        TO authenticated
        WITH CHECK (bucket_id = 'answer-sheets');
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'storage' AND tablename = 'objects'
          AND policyname = 'Allow authenticated reads'
    ) THEN
        CREATE POLICY "Allow authenticated reads"
        ON storage.objects FOR SELECT
        TO authenticated
        USING (bucket_id = 'answer-sheets');
    END IF;
END $$;

-- 2. PostgreSQL Table Migrations for Persistent PDF URLs & Metadata
ALTER TABLE answer_sheets
    ADD COLUMN IF NOT EXISTS pdf_url VARCHAR(1024) NULL;

ALTER TABLE answer_sheets
    ADD COLUMN IF NOT EXISTS pdf_data BYTEA NULL;

ALTER TABLE baskets
    ADD COLUMN IF NOT EXISTS question_paper_url VARCHAR(1024) NULL;

ALTER TABLE baskets
    ADD COLUMN IF NOT EXISTS rubric_url VARCHAR(1024) NULL;

ALTER TABLE reference_documents
    ADD COLUMN IF NOT EXISTS file_url VARCHAR(1024) NULL;

ALTER TABLE reference_documents
    ADD COLUMN IF NOT EXISTS file_data BYTEA NULL;

CREATE TABLE IF NOT EXISTS quick_extractions (
    id SERIAL PRIMARY KEY,
    file_name VARCHAR(255) NOT NULL,
    pdf_url VARCHAR(1024) NULL,
    pdf_data BYTEA NULL,
    model VARCHAR(128) NOT NULL,
    processing_time_seconds DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    usage_data JSONB NULL,
    extraction_data JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
