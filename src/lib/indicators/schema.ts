import { z } from "zod";

/**
 * Runtime schema and types for the files described in docs/INDICATOR_FORMAT.md.
 * scripts/indicator_format.py is the publishing side of the same contract.
 */
export const INDICATOR_FORMAT_VERSION = 1;

/** Official codes are digits. Census segments have none, so they use our own id. */
const areaCode = z.string().regex(/^(\d+|pyio-\d+-[0-9a-f]{8})$/);

export const paletteSchema = z.enum([
  "blue",
  "teal",
  "purple",
  "green",
  "orange",
  "brown",
]);

export const themeSchema = z.object({
  id: z.string(),
  label: z.string(),
  palette: paletteSchema,
});

export const geographySchema = z.object({
  id: z.string(),
  region_id: z.string(),
  level: z.enum(["neighborhood", "segment", "district", "department"]),
  label: z.string(),
  boundary_url: z.string().startsWith("/data/"),
  /** West, south, east, north of the whole boundary set. */
  bounds: z.tuple([z.number(), z.number(), z.number(), z.number()]),
  /** Joined in order to form the official area code. */
  code_properties: z.array(z.string()).min(1),
  /** Set when the code is not an official one. Shown with the code. */
  code_note: z.string().optional(),
  name_property: z.string(),
  parent_name_property: z.string().nullable(),
  area_count: z.number().int().positive(),
  /** Display names by code. Areas not listed use the boundary name. */
  area_names: z.record(areaCode, z.string()).nullable(),
  /** Areas drawn as points because the boundary file has no polygon for them. */
  point_areas: z
    .object({
      codes: z.array(areaCode).min(1),
      legend: z.string(),
      popup: z.string(),
    })
    .optional(),
});

export const basisSchema = z.enum([
  "census",
  "model_estimate",
  "survey_estimate",
  "projection",
  "classification",
  "point_count",
]);

const sourceSchema = z.object({
  name: z.string(),
  table: z.string(),
  url: z.url(),
  publication_url: z.url(),
  last_modified: z.string(),
  sha256: z.string(),
});

const referenceSchema = z.object({
  label: z.string(),
  value: z.number(),
  interval: z.tuple([z.number(), z.number()]).optional(),
  note: z.string().optional(),
});

const metadataSchema = z.object({
  format_version: z.literal(INDICATOR_FORMAT_VERSION),
  id: z.string(),
  label: z.string(),
  description: z.string(),
  theme: z.string(),
  group: z.string().nullable(),
  geography: z.string(),
  geography_level: geographySchema.shape.level,
  unit: z.string(),
  unit_suffix: z.string(),
  decimals: z.number().int().min(0),
  year: z.number().int(),
  basis: basisSchema,
  source: sourceSchema,
  license: z.object({ name: z.string(), url: z.url() }),
  /** A limit the reader must see without opening the notes. */
  notes: z.array(z.string()),
  classification: z
    .object({
      breaks: z.array(z.number()).min(1).max(6),
      /** Legend text by class, for ordered levels and whole counts. */
      labels: z.array(z.string()).optional(),
    })
    .refine(
      ({ breaks, labels }) => !labels || labels.length === breaks.length + 1,
      "classification needs one label for each class",
    ),
  reference: referenceSchema.nullable(),
  interval_label: z.string().optional(),
  /**
   * Flags areas whose value in the detail `detail` is above `limit`, or below
   * it. With `applies_to`, the flag is about that detail and not the mapped value.
   */
  reliability: z
    .object({
      detail: z.string(),
      limit: z.number(),
      label: z.string(),
      flag_when: z.enum(["above", "below"]).optional(),
      applies_to: z.string().optional(),
    })
    .optional(),
  /** Shown in the legend without opening the notes. */
  warning: z.string().optional(),
  /** Short limits shown in the legend and in every popup, without a warning color. */
  key_notes: z.array(z.string()).optional(),
});

export const indicatorSummarySchema = metadataSchema.extend({
  /** Path of the indicator file, relative to index.json. */
  path: z.string(),
});

const areaValues = z.record(areaCode, z.number().nullable());

export const indicatorSchema = metadataSchema.extend({
  values: areaValues,
  missing: z.record(areaCode, z.string()),
  intervals: z.record(areaCode, z.tuple([z.number(), z.number()])).optional(),
  /** Shown only in the popup of that area. */
  area_notes: z.record(areaCode, z.string()).optional(),
  details: z
    .array(
      z.object({
        id: z.string(),
        label: z.string(),
        unit: z.string(),
        unit_suffix: z.string(),
        decimals: z.number().int().min(0),
        values: areaValues,
      }),
    )
    .optional(),
});

export const indicatorIndexSchema = z.object({
  format_version: z.literal(INDICATOR_FORMAT_VERSION),
  region_id: z.string(),
  themes: z.array(themeSchema),
  bases: z.record(z.string(), z.string()),
  missing_reasons: z.record(z.string(), z.string()),
  geographies: z.array(geographySchema),
  indicators: z.array(indicatorSummarySchema),
});

export type IndicatorPalette = z.infer<typeof paletteSchema>;
export type IndicatorTheme = z.infer<typeof themeSchema>;
export type IndicatorGeography = z.infer<typeof geographySchema>;
export type IndicatorBasis = z.infer<typeof basisSchema>;
export type IndicatorSummary = z.infer<typeof indicatorSummarySchema>;
export type Indicator = z.infer<typeof indicatorSchema>;
export type IndicatorIndex = z.infer<typeof indicatorIndexSchema>;
